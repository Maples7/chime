import CoreML
import Darwin
import Foundation
import os

/// Pure Foundation + CoreML Stage-2 Top-K (`K <= 6`) neural candidate reranker for
/// `ChimeKeyboard.appex` (`DES-370 §1.3`).
///
/// Architectural & Jetsam invariants:
/// - **Zero SwiftUI, zero MLX/Metal**: uses `MLModelConfiguration.computeUnits = .cpuAndNeuralEngine`
///   exclusively so Metal shaders are never compiled inside the keyboard extension.
/// - **iOS 18+ `MLState` shared-prefix KV reuse**: prefills left context once into `[4, 2, 64, 64]`
///   fp16 KV state (`64 KiB` per tensor) and reuses slots `[0 ..< L]` across all `<= 6` candidates.
/// - **Hard Jetsam self-defense**: checks `os_proc_available_memory()` before loading AND before
///   every rescore; refuses to load or immediately unloads whenever headroom `< 24 MB`.
/// - **Graceful degradation**: no-ops cleanly on iOS 17 or when `ChimeIOS4L.mlmodelc` is not installed.
public final class CoreMLMicroReranker: @unchecked Sendable {
    public static let shared = CoreMLMicroReranker()

    /// Darwin notification posted by `MicroModelStore` when the micro model is installed or deleted.
    public static let modelChangedNotificationName = "group.app.tyrchen.chime.microModelChanged"

    /// Hard DES-370 §1.3 execution limits.
    public static let maxCandidates: Int = 6
    public static let maxScoredTokensPerCandidate: Int = 16
    public static let maxSequenceLength: Int = 64
    public static let maxLeftContextTokens: Int = maxSequenceLength - maxScoredTokensPerCandidate
    public static let minimumAvailableMemoryBytes: UInt64 = 24 * 1024 * 1024
    public static let compiledModelFilename = "ChimeIOS4L.mlmodelc"
    public static let vocabFilename = "vocab.json"

    private struct AtomicState: Sendable {
        var latestGeneration: UInt64 = 0
        var cancelEpoch: UInt64 = 0
        var memoryCooldownUntil: Date = .distantPast
        var filesPresent: Bool = false
    }

    private let customModelDirectory: URL?
    private let workerQueue = DispatchQueue(
        label: "app.tyrchen.chime.ios.micro-reranker",
        qos: .userInitiated
    )
    private let stateLock = OSAllocatedUnfairLock(initialState: AtomicState())
    private var modelChangedObserver: ChimeDarwinNotifier?

    // Exclusively owned and accessed on `workerQueue`.
    private var model: MLModel?
    private var vocab: MicroVocab?
    private var kvStateStorage: AnyObject?

    public init(modelDirectory: URL? = nil) {
        self.customModelDirectory = modelDirectory
        refreshFilePresenceFlag()
        if modelDirectory == nil {
            modelChangedObserver = ChimeDarwinNotifier(name: Self.modelChangedNotificationName) { [weak self] in
                self?.reloadModelStatus()
            }
        }
    }

    /// Default App Group model storage path: `group.app.tyrchen.chime/models/micro_snlm/`.
    public static func defaultModelDirectory() -> URL? {
        ChimeAppGroup.containerURL?
            .appendingPathComponent("models", isDirectory: true)
            .appendingPathComponent("micro_snlm", isDirectory: true)
    }

    /// Returns `true` only on iOS 18+ when the compiled model + vocab exist on disk,
    /// memory pressure cooldown is not active, and `os_proc_available_memory() >= 24 MB`.
    public var isAvailable: Bool {
        guard #available(iOS 18.0, *) else {
            return false
        }
        guard Self.hasSufficientMemory() else {
            return false
        }
        let snapshot = stateLock.withLock { $0 }
        guard snapshot.filesPresent, Date() >= snapshot.memoryCooldownUntil else {
            return false
        }
        return true
    }

    /// Immediately cancels all in-flight rescore tasks and drops loaded model/vocab/KV references.
    public func handleMemoryWarning() {
        stateLock.withLock { state in
            state.cancelEpoch &+= 1
            state.memoryCooldownUntil = Date().addingTimeInterval(30.0)
        }
        workerQueue.async { [weak self] in
            self?.unloadLockedOnWorkerQueue()
        }
    }

    /// Cancels any queued or in-flight rescore without unloading the resident ANE model handle.
    public func cancelPending() {
        stateLock.withLock { state in
            state.cancelEpoch &+= 1
        }
    }

    /// Re-checks disk artifacts (e.g. after `MicroModelStore` installs or deletes the pack)
    /// and unloads any previously loaded model so the next rescore picks up the latest files.
    public func reloadModelStatus() {
        stateLock.withLock { state in
            state.cancelEpoch &+= 1
            state.memoryCooldownUntil = .distantPast
        }
        refreshFilePresenceFlag()
        workerQueue.async { [weak self] in
            self?.unloadLockedOnWorkerQueue()
        }
    }

    /// Stage-2 neural reranking for Top-K (`K <= 6`) Stage-1 candidates sharing `leftContext`.
    ///
    /// - Parameters:
    ///   - leftContext: Committed text immediately preceding the current preedit cursor.
    ///   - candidates: Stage-1 candidate strings ordered by lattice score (best first).
    ///   - generation: Monotonic keystroke generation; any newer `generation` cancels this request.
    ///   - completion: Called on `@MainActor` with reordered original indices (`0..<candidates.count`)
    ///     when neural scoring changes the order, or `nil` when cancelled, degraded, or unchanged.
    public func rescore(
        leftContext: String,
        candidates: [String],
        generation: UInt64,
        completion: @escaping @MainActor ([Int]?) -> Void
    ) {
        let capturedEpoch: UInt64 = stateLock.withLock { state in
            if generation >= state.latestGeneration {
                state.latestGeneration = generation
            }
            return state.cancelEpoch
        }

        guard #available(iOS 18.0, *) else {
            DispatchQueue.main.async {
                completion(nil)
            }
            return
        }

        guard candidates.count >= 2 else {
            DispatchQueue.main.async {
                completion(nil)
            }
            return
        }

        guard isAvailable else {
            if !Self.hasSufficientMemory() {
                workerQueue.async { [weak self] in
                    self?.unloadLockedOnWorkerQueue()
                }
            }
            DispatchQueue.main.async {
                completion(nil)
            }
            return
        }

        workerQueue.async { [weak self] in
            guard let self else {
                DispatchQueue.main.async { completion(nil) }
                return
            }
            let result = self.performRescoreOnWorkerQueue(
                leftContext: leftContext,
                candidates: candidates,
                generation: generation,
                expectedEpoch: capturedEpoch
            )
            let stillCurrent = self.isRequestCurrent(generation: generation, expectedEpoch: capturedEpoch)
            DispatchQueue.main.async {
                completion(stillCurrent ? result : nil)
            }
        }
    }

    // MARK: - Worker Queue Execution

    @available(iOS 18.0, *)
    private func performRescoreOnWorkerQueue(
        leftContext: String,
        candidates: [String],
        generation: UInt64,
        expectedEpoch: UInt64
    ) -> [Int]? {
        guard isRequestCurrent(generation: generation, expectedEpoch: expectedEpoch) else {
            return nil
        }

        // Hard Jetsam gate before every rescore: unload immediately if headroom < 24 MB.
        guard Self.hasSufficientMemory() else {
            unloadLockedOnWorkerQueue()
            return nil
        }

        guard ensureModelLoadedOnWorkerQueue(),
              let loadedModel = model,
              let loadedVocab = vocab,
              let kvState = kvStateStorage as? MLState
        else {
            return nil
        }

        let topKCount = min(candidates.count, Self.maxCandidates)
        let topCandidates = Array(candidates.prefix(topKCount))

        // Tokenize left context (bounded to <= 48 trailing tokens; prepend <bos> if empty so L >= 1).
        var prefixTokens = loadedVocab.encode(leftContext)
        if prefixTokens.count > Self.maxLeftContextTokens {
            prefixTokens = Array(prefixTokens.suffix(Self.maxLeftContextTokens))
        }
        if prefixTokens.isEmpty {
            prefixTokens = [loadedVocab.bosTokenID]
        }
        let prefixLen = prefixTokens.count

        // Tokenize each candidate, capped at <= 16 tokens per DES-370 §1.3.
        let encodedCandidates: [[Int32]] = topCandidates.map { text in
            let ids = loadedVocab.encode(text)
            if ids.count > Self.maxScoredTokensPerCandidate {
                return Array(ids.prefix(Self.maxScoredTokensPerCandidate))
            }
            return ids
        }

        guard isRequestCurrent(generation: generation, expectedEpoch: expectedEpoch),
              Self.hasSufficientMemory()
        else {
            if !Self.hasSufficientMemory() {
                unloadLockedOnWorkerQueue()
            }
            return nil
        }

        // Step 1: Single prefill of shared left context into MLState slots [0 ..< prefixLen].
        guard let prefillLogits = runStatefulForward(
            model: loadedModel,
            state: kvState,
            tokens: prefixTokens,
            cachePos: 0
        ) else {
            return nil
        }

        let vocabSize = loadedVocab.vocabSize
        // Precompute log-Z for the last prefill position to score every candidate's first token in O(1).
        guard let prefixLastLogZ = Self.rowLogSumExp(
            logits: prefillLogits,
            rowIndex: prefixLen - 1,
            vocabSize: vocabSize
        ) else {
            return nil
        }

        // Step 2: Score each Top-K candidate reusing the shared left-context KV cache [0 ..< prefixLen].
        // Candidate c overwrites only slots [prefixLen ..< prefixLen + m - 1] with an explicit causal mask
        // so left-context KV entries are untouched across all <= 6 candidates.
        var scored: [(index: Int, score: Float)] = []
        scored.reserveCapacity(topKCount)

        for (idx, candTokens) in encodedCandidates.enumerated() {
            if !isRequestCurrent(generation: generation, expectedEpoch: expectedEpoch) {
                return nil
            }
            if !Self.hasSufficientMemory() {
                unloadLockedOnWorkerQueue()
                return nil
            }

            guard let firstTok = candTokens.first else {
                scored.append((idx, -1e9))
                continue
            }

            // Score first candidate token directly from prefill's final-position logits.
            guard let firstLogit = Self.readLogit(
                logits: prefillLogits,
                rowIndex: prefixLen - 1,
                tokenID: Int(firstTok),
                vocabSize: vocabSize
            ) else {
                return nil
            }
            var totalLogProb: Float = firstLogit - prefixLastLogZ

            // For multi-token candidates, score remaining tokens in one batched forward call at `cachePos = prefixLen`.
            if candTokens.count > 1 {
                let feedTokens = Array(candTokens.dropLast())
                guard let candLogits = runStatefulForward(
                    model: loadedModel,
                    state: kvState,
                    tokens: feedTokens,
                    cachePos: prefixLen
                ) else {
                    return nil
                }

                for step in 0..<feedTokens.count {
                    let targetTok = Int(candTokens[step + 1])
                    guard let logZ = Self.rowLogSumExp(logits: candLogits, rowIndex: step, vocabSize: vocabSize),
                          let targetLogit = Self.readLogit(
                              logits: candLogits,
                              rowIndex: step,
                              tokenID: targetTok,
                              vocabSize: vocabSize
                          )
                    else {
                        return nil
                    }
                    totalLogProb += (targetLogit - logZ)
                }
            }

            // Mild Stage-1 rank tie-breaker prevents jitter when neural scores are nearly tied.
            let stage1PriorTieBreaker = -0.05 * Float(idx)
            scored.append((idx, totalLogProb + stage1PriorTieBreaker))
        }

        // Stable descending sort by combined neural score.
        let sortedTop = scored.sorted { lhs, rhs in
            if abs(lhs.score - rhs.score) > 1e-4 {
                return lhs.score > rhs.score
            }
            return lhs.index < rhs.index
        }

        var reorderedIndices = sortedTop.map(\.index)
        if candidates.count > topKCount {
            reorderedIndices.append(contentsOf: topKCount..<candidates.count)
        }

        // Return `nil` if ordering is identical to Stage-1 to avoid unnecessary UI updates.
        let isIdentity = reorderedIndices.enumerated().allSatisfy { offset, element in
            offset == element
        }
        return isIdentity ? nil : reorderedIndices
    }

    @available(iOS 18.0, *)
    private func ensureModelLoadedOnWorkerQueue() -> Bool {
        if model != nil && vocab != nil && kvStateStorage != nil {
            return true
        }
        // Hard Jetsam gate before loading: refuse to map model if headroom < 24 MB.
        guard Self.hasSufficientMemory() else {
            unloadLockedOnWorkerQueue()
            return false
        }
        guard let dir = resolvedModelDirectory() else {
            return false
        }
        let compiledURL = dir.appendingPathComponent(Self.compiledModelFilename, isDirectory: true)
        let vocabURL = dir.appendingPathComponent(Self.vocabFilename, isDirectory: false)
        let fm = FileManager.default
        guard fm.fileExists(atPath: compiledURL.path),
              fm.fileExists(atPath: vocabURL.path)
        else {
            stateLock.withLock { $0.filesPresent = false }
            return false
        }

        guard let loadedVocab = MicroVocab.load(from: vocabURL) else {
            return false
        }

        let config = MLModelConfiguration()
        // Strictly CPU + ANE only — never `.all` GPU/Metal fallback inside `ChimeKeyboard.appex`.
        config.computeUnits = .cpuAndNeuralEngine

        guard let loadedModel = try? MLModel(contentsOf: compiledURL, configuration: config) else {
            return false
        }
        let state = loadedModel.makeState()

        // Re-verify memory headroom after load; immediately unload if loading pushed us under 24 MB.
        guard Self.hasSufficientMemory() else {
            unloadLockedOnWorkerQueue()
            return false
        }

        self.model = loadedModel
        self.vocab = loadedVocab
        self.kvStateStorage = state
        return true
    }

    private func unloadLockedOnWorkerQueue() {
        model = nil
        vocab = nil
        kvStateStorage = nil
    }

    @available(iOS 18.0, *)
    private func runStatefulForward(
        model: MLModel,
        state: MLState,
        tokens: [Int32],
        cachePos: Int
    ) -> MLMultiArray? {
        let qLen = tokens.count
        guard qLen > 0, cachePos >= 0, cachePos + qLen <= Self.maxSequenceLength else {
            return nil
        }

        guard let inputIDs = try? MLMultiArray(shape: [1, NSNumber(value: qLen)], dataType: .int32),
              let cachePosArr = try? MLMultiArray(shape: [1], dataType: .int32),
              let causalMask = try? MLMultiArray(
                  shape: [1, 1, NSNumber(value: qLen), NSNumber(value: Self.maxSequenceLength)],
                  dataType: .float16
              )
        else {
            return nil
        }

        let idPtr = inputIDs.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<qLen {
            idPtr[i] = tokens[i]
        }

        let posPtr = cachePosArr.dataPointer.assumingMemoryBound(to: Int32.self)
        posPtr[0] = Int32(cachePos)

        fillCausalMask(causalMask, startPos: cachePos, qLen: qLen, maxSeqLen: Self.maxSequenceLength)

        guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: inputIDs),
            "cache_pos": MLFeatureValue(multiArray: cachePosArr),
            "causal_mask": MLFeatureValue(multiArray: causalMask),
        ]),
            let output = try? model.prediction(from: provider, using: state)
        else {
            return nil
        }

        return output.featureValue(for: "logits")?.multiArrayValue
    }

    private func fillCausalMask(_ mask: MLMultiArray, startPos: Int, qLen: Int, maxSeqLen: Int) {
        #if arch(arm64)
        let ptr = mask.dataPointer.assumingMemoryBound(to: Float16.self)
        let negInf = Float16(-10000.0)
        let zero = Float16(0.0)
        for i in 0..<qLen {
            let absPos = startPos + i
            let rowOffset = i * maxSeqLen
            for j in 0..<maxSeqLen {
                ptr[rowOffset + j] = (j <= absPos) ? zero : negInf
            }
        }
        #else
        for i in 0..<qLen {
            let absPos = startPos + i
            let rowOffset = i * maxSeqLen
            for j in 0..<maxSeqLen {
                mask[rowOffset + j] = NSNumber(value: (j <= absPos) ? Float(0.0) : Float(-10000.0))
            }
        }
        #endif
    }

    // MARK: - Fast Logit Math

    private static func rowLogSumExp(logits: MLMultiArray, rowIndex: Int, vocabSize: Int) -> Float? {
        let rowOffset = rowIndex * vocabSize
        guard rowOffset >= 0, rowOffset + vocabSize <= logits.count else {
            return nil
        }

        switch logits.dataType {
        case .float16:
            #if arch(arm64)
            let ptr = logits.dataPointer.assumingMemoryBound(to: Float16.self)
            var maxVal: Float = -.greatestFiniteMagnitude
            for v in 0..<vocabSize {
                let x = Float(ptr[rowOffset + v])
                if x > maxVal { maxVal = x }
            }
            var sumExp: Float = 0.0
            for v in 0..<vocabSize {
                sumExp += expf(Float(ptr[rowOffset + v]) - maxVal)
            }
            return maxVal + logf(max(sumExp, 1e-12))
            #else
            return fallbackRowLogSumExp(logits: logits, rowOffset: rowOffset, vocabSize: vocabSize)
            #endif
        case .float32:
            let ptr = logits.dataPointer.assumingMemoryBound(to: Float.self)
            var maxVal: Float = -.greatestFiniteMagnitude
            for v in 0..<vocabSize {
                let x = ptr[rowOffset + v]
                if x > maxVal { maxVal = x }
            }
            var sumExp: Float = 0.0
            for v in 0..<vocabSize {
                sumExp += expf(ptr[rowOffset + v] - maxVal)
            }
            return maxVal + logf(max(sumExp, 1e-12))
        default:
            return fallbackRowLogSumExp(logits: logits, rowOffset: rowOffset, vocabSize: vocabSize)
        }
    }

    private static func fallbackRowLogSumExp(logits: MLMultiArray, rowOffset: Int, vocabSize: Int) -> Float {
        var maxVal: Float = -.greatestFiniteMagnitude
        for v in 0..<vocabSize {
            let x = logits[rowOffset + v].floatValue
            if x > maxVal { maxVal = x }
        }
        var sumExp: Float = 0.0
        for v in 0..<vocabSize {
            sumExp += expf(logits[rowOffset + v].floatValue - maxVal)
        }
        return maxVal + logf(max(sumExp, 1e-12))
    }

    private static func readLogit(logits: MLMultiArray, rowIndex: Int, tokenID: Int, vocabSize: Int) -> Float? {
        guard tokenID >= 0, tokenID < vocabSize else {
            return nil
        }
        let idx = rowIndex * vocabSize + tokenID
        guard idx >= 0, idx < logits.count else {
            return nil
        }
        switch logits.dataType {
        case .float16:
            #if arch(arm64)
            return Float(logits.dataPointer.assumingMemoryBound(to: Float16.self)[idx])
            #else
            return logits[idx].floatValue
            #endif
        case .float32:
            return logits.dataPointer.assumingMemoryBound(to: Float.self)[idx]
        default:
            return logits[idx].floatValue
        }
    }

    // MARK: - Helpers & Memory Guard

    private func resolvedModelDirectory() -> URL? {
        customModelDirectory ?? Self.defaultModelDirectory()
    }

    private func refreshFilePresenceFlag() {
        guard let dir = resolvedModelDirectory() else {
            stateLock.withLock { $0.filesPresent = false }
            return
        }
        let fm = FileManager.default
        let hasModel = fm.fileExists(atPath: dir.appendingPathComponent(Self.compiledModelFilename).path)
        let hasVocab = fm.fileExists(atPath: dir.appendingPathComponent(Self.vocabFilename).path)
        stateLock.withLock { $0.filesPresent = hasModel && hasVocab }
    }

    private func isRequestCurrent(generation: UInt64, expectedEpoch: UInt64) -> Bool {
        stateLock.withLock { state in
            state.cancelEpoch == expectedEpoch && state.latestGeneration == generation
        }
    }

    /// Queries real kernel Jetsam headroom via `os_proc_available_memory()` (`<os/proc.h>`).
    public static func availableMemoryBytes() -> UInt64 {
        #if os(iOS) || os(tvOS) || os(watchOS) || os(visionOS)
        return UInt64(os_proc_available_memory())
        #else
        return 0
        #endif
    }

    private static func hasSufficientMemory() -> Bool {
        availableMemoryBytes() >= minimumAvailableMemoryBytes
    }
}

// MARK: - Lightweight Greedy Vocabulary Tokenizer

/// Zero-dependency pure-Foundation longest-match tokenizer reading `vocab.json`
/// (`chime_ios_micro_vocab_v1` structured schema or flat `{"token": id}` map).
private struct MicroVocab: Sendable {
    let vocabSize: Int
    let bosTokenID: Int32
    let eosTokenID: Int32
    let unkTokenID: Int32
    let tokenToID: [String: Int32]
    let maxPieceLength: Int

    private struct StructuredVocabFile: Decodable {
        let vocabSize: Int?
        let bosTokenID: Int32?
        let eosTokenID: Int32?
        let unkTokenID: Int32?
        let tokens: [String: Int32]

        enum CodingKeys: String, CodingKey {
            case vocabSize = "vocab_size"
            case bosTokenID = "bos_token_id"
            case eosTokenID = "eos_token_id"
            case unkTokenID = "unk_token_id"
            case tokens
        }
    }

    static func load(from url: URL) -> MicroVocab? {
        guard let data = try? Data(contentsOf: url) else {
            return nil
        }
        let decoder = JSONDecoder()
        if let structured = try? decoder.decode(StructuredVocabFile.self, from: data) {
            let maxLen = min(16, structured.tokens.keys.reduce(1) { max($0, $1.count) })
            return MicroVocab(
                vocabSize: structured.vocabSize ?? max(16384, structured.tokens.count),
                bosTokenID: structured.bosTokenID ?? 1,
                eosTokenID: structured.eosTokenID ?? 2,
                unkTokenID: structured.unkTokenID ?? 3,
                tokenToID: structured.tokens,
                maxPieceLength: maxLen
            )
        }
        if let flat = try? decoder.decode([String: Int32].self, from: data) {
            let maxLen = min(16, flat.keys.reduce(1) { max($0, $1.count) })
            return MicroVocab(
                vocabSize: max(16384, flat.count),
                bosTokenID: flat["<bos>"] ?? 1,
                eosTokenID: flat["<eos>"] ?? 2,
                unkTokenID: flat["<unk>"] ?? 3,
                tokenToID: flat,
                maxPieceLength: maxLen
            )
        }
        return nil
    }

    func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        let chars = Array(text)
        var ids: [Int32] = []
        ids.reserveCapacity(chars.count)

        var idx = 0
        while idx < chars.count {
            let maxTry = min(maxPieceLength, chars.count - idx)
            var matchedID: Int32?
            var matchedLen = 1

            for len in stride(from: maxTry, through: 1, by: -1) {
                let piece = String(chars[idx..<(idx + len)])
                if let id = tokenToID[piece] {
                    matchedID = id
                    matchedLen = len
                    break
                }
            }

            ids.append(matchedID ?? unkTokenID)
            idx += matchedLen
        }
        return ids
    }
}
