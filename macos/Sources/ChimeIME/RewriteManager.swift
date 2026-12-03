import CryptoKit
import Foundation
import os

private let rewriteLog = Logger(subsystem: "app.tyrchen.inputmethod.Chime", category: "rewrite")

/// Descriptor for an optional on-demand local Qwen3 Instruct rewrite model pack.
public struct RewriteModelPackSpec: Identifiable, Codable, Sendable, Equatable {
    public let id: String
    public let displayName: String
    public let shortName: String
    public let approxSizeText: String
    public let approxBytes: UInt64
    public let archiveName: String
    public let defaultDownloadURL: String
    public let isDefault: Bool

    public init(
        id: String,
        displayName: String,
        shortName: String,
        approxSizeText: String,
        approxBytes: UInt64,
        archiveName: String,
        defaultDownloadURL: String,
        isDefault: Bool
    ) {
        self.id = id
        self.displayName = displayName
        self.shortName = shortName
        self.approxSizeText = approxSizeText
        self.approxBytes = approxBytes
        self.archiveName = archiveName
        self.defaultDownloadURL = defaultDownloadURL
        self.isDefault = isDefault
    }

    public static let qwen3_1_7b = RewriteModelPackSpec(
        id: "qwen3-1.7b-instruct-4bit-g64",
        displayName: "Qwen3-1.7B Instruct（推荐默认 · 4-bit MLX）",
        shortName: "Qwen3 1.7B",
        approxSizeText: "约 1.05 GB",
        approxBytes: 1_050_000_000,
        archiveName: "chime-rewrite-qwen3-1.7b-instruct-4bit-g64.zip",
        defaultDownloadURL: "https://github.com/tyrchen/chime/releases/latest/download/chime-rewrite-qwen3-1.7b-instruct-4bit-g64.zip",
        isDefault: true
    )

    public static let qwen3_4b = RewriteModelPackSpec(
        id: "qwen3-4b-instruct-4bit-g64",
        displayName: "Qwen3-4B Instruct（高阶润色 · 4-bit MLX）",
        shortName: "Qwen3 4B",
        approxSizeText: "约 2.35 GB",
        approxBytes: 2_350_000_000,
        archiveName: "chime-rewrite-qwen3-4b-instruct-4bit-g64.zip",
        defaultDownloadURL: "https://github.com/tyrchen/chime/releases/latest/download/chime-rewrite-qwen3-4b-instruct-4bit-g64.zip",
        isDefault: false
    )
}

/// Completed multi-turn follow-up refinement turn mirrored to `chime_rewrite::FollowUpTurn`.
public struct RewriteFollowUpTurn: Codable, Sendable, Equatable {
    public let instruction: String
    public let response: String

    public init(instruction: String, response: String) {
        self.instruction = instruction
        self.response = response
    }
}

/// Completion telemetry returned when a rewrite generation finishes cleanly.
public struct RewriteCompletionStats: Sendable, Equatable {
    public let finalText: String
    public let tokensGenerated: Int
    public let ttftMs: UInt64
    public let totalMs: UInt64
    public let tokensPerSecond: Double

    public init(
        finalText: String,
        tokensGenerated: Int,
        ttftMs: UInt64,
        totalMs: UInt64
    ) {
        self.finalText = finalText
        self.tokensGenerated = tokensGenerated
        self.ttftMs = ttftMs
        self.totalMs = totalMs
        let decodeMs = totalMs > ttftMs ? (totalMs - ttftMs) : max(1, totalMs)
        self.tokensPerSecond = tokensGenerated > 0
            ? (Double(tokensGenerated) * 1000.0 / Double(max(1, decodeMs)))
            : 0.0
    }
}

/// Live observable state of the local offline rewrite session.
public enum RewriteState: Sendable, Equatable {
    case idle
    case loadingModel
    case streaming(text: String, tokensGenerated: Int, tokensPerSecond: Double)
    case completed(RewriteCompletionStats)
    case cancelled
    case failed(String)
}

// MARK: - NDJSON Worker Wire DTOs (mirroring `crates/rewrite/src/worker.rs`)

private struct InboundLoadCmd: Encodable {
    let type = "load"
    let model_dir: String
}

private struct InboundRewriteCmd: Encodable {
    let type = "rewrite"
    let request_id: UInt64
    let selected_text: String
    let instruction: String
    let follow_up_history: [RewriteFollowUpTurn]
}

private struct InboundCancelCmd: Encodable {
    let type = "cancel"
    let request_id: UInt64
}

private struct InboundShutdownCmd: Encodable {
    let type = "shutdown"
}

private struct OutboundWorkerEvent: Decodable, Sendable {
    let type: String
    let model_dir: String?
    let request_id: UInt64?
    let text: String?
    let final_text: String?
    let tokens_generated: Int?
    let ttft_ms: UInt64?
    let total_ms: UInt64?
    let message: String?
}

/// Thread-safe wrapper for the background `stdout` reader pipe attached to `Chime --rewrite-worker`.
private final class RewriteWorkerConnection: @unchecked Sendable {
    let process: Process
    let stdinPipe: Pipe
    let stdoutPipe: Pipe
    private let writeLock = NSLock()
    private var closed = false

    init(
        executableURL: URL,
        onEvent: @escaping @Sendable (OutboundWorkerEvent) -> Void,
        onExit: @escaping @Sendable (Int32) -> Void
    ) throws {
        let proc = Process()
        proc.executableURL = executableURL
        proc.arguments = ["--rewrite-worker"]

        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice

        self.process = proc
        self.stdinPipe = inPipe
        self.stdoutPipe = outPipe

        try proc.run()

        let readHandle = outPipe.fileHandleForReading
        let queue = DispatchQueue(label: "app.tyrchen.chime.rewrite.stdout", qos: .userInitiated)
        queue.async {
            var buffer = Data()
            let decoder = JSONDecoder()
            while true {
                let chunk = readHandle.availableData
                if chunk.isEmpty {
                    break
                }
                buffer.append(chunk)
                while let nlIndex = buffer.firstIndex(of: 0x0A) {
                    let lineData = buffer.subdata(in: buffer.startIndex..<nlIndex)
                    buffer.removeSubrange(buffer.startIndex...nlIndex)
                    guard !lineData.isEmpty else { continue }
                    if let ev = try? decoder.decode(OutboundWorkerEvent.self, from: lineData) {
                        onEvent(ev)
                    }
                }
            }
            proc.waitUntilExit()
            onExit(proc.terminationStatus)
        }
    }

    func send<T: Encodable>(_ payload: T) -> Bool {
        writeLock.lock()
        defer { writeLock.unlock() }
        guard !closed, process.isRunning else { return false }
        guard var data = try? JSONEncoder().encode(payload) else { return false }
        data.append(0x0A)
        do {
            try stdinPipe.fileHandleForWriting.write(contentsOf: data)
            return true
        } catch {
            return false
        }
    }

    func shutdown() {
        _ = send(InboundShutdownCmd())
        writeLock.lock()
        if !closed {
            closed = true
            try? stdinPipe.fileHandleForWriting.close()
        }
        writeLock.unlock()
        if process.isRunning {
            process.terminate()
        }
    }
}

/// Manages the isolated `Chime --rewrite-worker` subprocess, optional on-demand local Qwen3
/// Instruct model packs (`~/Library/Application Support/Chime/rewrite-models/`), 16 GiB RAM
/// voice-worker mutual-exclusion policy, and fast deterministic intent routing.
@MainActor
public final class RewriteManager: ObservableObject {
    public static let shared = RewriteManager()

    /// 16 GiB physical memory threshold below/at which `--voice-worker` is evicted before spawning
    /// `--rewrite-worker` so unified memory stays comfortable.
    public nonisolated static let lowMemoryEvictionThresholdBytes: UInt64 = 17_179_869_184

    /// Catalog of official optional on-demand Rewrite Model Packs.
    public nonisolated static let availablePacks: [RewriteModelPackSpec] = [
        .qwen3_1_7b,
        .qwen3_4b
    ]

    @Published public private(set) var state: RewriteState = .idle
    @Published public private(set) var installedPackId: String?
    @Published public private(set) var diskUsageBytes: UInt64 = 0
    @Published public private(set) var downloadProgressMessage: String?
    @Published public private(set) var downloadFraction: Double?
    @Published public private(set) var downloadErrorMessage: String?
    @Published public private(set) var activeRequestId: UInt64 = 0
    @Published public private(set) var isWorkerRunning: Bool = false

    /// Hook invoked right before booting `--rewrite-worker` when
    /// `shouldEvictVoiceWorkerBeforeRewrite()` returns `true` (so host shuts down `--voice-worker`).
    public var onWillStartWorker: (() -> Void)?
    /// Streaming delta callback `(requestId, accumulatedText, tokensGenerated, tokensPerSecond)`.
    public var onDelta: ((UInt64, String, Int, Double) -> Void)?
    /// Completion callback `(requestId, stats)`.
    public var onDone: ((UInt64, RewriteCompletionStats) -> Void)?
    /// Cancellation callback `(requestId)`.
    public var onCancelled: ((UInt64) -> Void)?
    /// Error callback `(requestId, message)`.
    public var onError: ((UInt64, String) -> Void)?

    public let rootDirectory: URL

    private var connection: RewriteWorkerConnection?
    private var loadedModelDir: String?
    private var nextRequestSeq: UInt64 = 0
    private var activeAccumulatedText: String = ""
    private var activeRequestStartTime: CFAbsoluteTime = 0
    private var activeFirstTokenTime: CFAbsoluteTime?
    private var downloadTask: Task<Void, Never>?

    public init(rootDirectory: URL? = nil) {
        let isDefaultRoot = rootDirectory == nil
        if let rootDirectory {
            self.rootDirectory = rootDirectory
        } else {
            self.rootDirectory = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support/Chime/rewrite-models", isDirectory: true)
        }
        refreshInstalledState()
        if isDefaultRoot && isPackInstalled(RewriteModelPackSpec.qwen3_1_7b.id) {
            Task { @MainActor [weak self] in
                await self?.syncRewriteLoraOverlayIfNeeded()
            }
        }
    }

    // MARK: - Memory Policy & Intent Routing

    /// Returns `true` on Macs with `<= 16 GiB` unified memory (`17_179_869_184` bytes), signalling
    /// the host to shut down `--voice-worker` before starting `--rewrite-worker`.
    public nonisolated static func shouldEvictVoiceWorkerBeforeRewrite() -> Bool {
        ProcessInfo.processInfo.physicalMemory <= lowMemoryEvictionThresholdBytes
    }

    /// Deterministic `< 0.2 ms` Swift mirror of `chime_rewrite::classify_selection_intent` for
    /// instant UI routing before spawning `--rewrite-worker`.
    public nonisolated static func isRewriteInstruction(selectedText: String, utterance: String) -> Bool {
        guard !selectedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return false
        }
        let normalized = normalizeUtterance(utterance)
        guard !normalized.isEmpty else { return false }
        return isChineseImperative(normalized) || isEnglishImperative(normalized)
    }

    // MARK: - Model Pack Discovery & Management

    /// Returns the first valid installed Rewrite Model Pack (preferring default `1.7B` or `4B`).
    public func installedPack() -> RewriteModelPackSpec? {
        for spec in Self.availablePacks where isPackInstalled(spec.id) {
            return spec
        }
        return nil
    }

    /// Returns the filesystem directory URL of the currently installed rewrite model pack.
    public func installedPackDirectory() -> URL? {
        guard let spec = installedPack() else { return nil }
        return packDirectory(for: spec.id)
    }

    public func packDirectory(for packId: String) -> URL {
        rootDirectory.appendingPathComponent(packId, isDirectory: true)
    }

    public func isPackInstalled(_ packId: String) -> Bool {
        Self.isValidRewriteModelDirectory(packDirectory(for: packId))
    }

    /// Validates that `dir` contains `config.json`, weights (`model.safetensors` or
    /// `model.safetensors.index.json`), and tokenizer files (`tokenizer.json` or `vocab.json` +
    /// `merges.txt`).
    public nonisolated static func isValidRewriteModelDirectory(_ dir: URL) -> Bool {
        func hasNonEmptyFile(_ name: String) -> Bool {
            let url = dir.appendingPathComponent(name)
            let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return vals?.isRegularFile == true && (vals?.fileSize ?? 0) > 0
        }
        let hasConfig = hasNonEmptyFile("config.json")
        let hasWeights = hasNonEmptyFile("model.safetensors") || hasNonEmptyFile("model.safetensors.index.json")
        let hasTokenizer = hasNonEmptyFile("tokenizer.json")
            || (hasNonEmptyFile("vocab.json") && hasNonEmptyFile("merges.txt"))
        return hasConfig && hasWeights && hasTokenizer
    }

    public func refreshInstalledState() {
        installedPackId = installedPack()?.id
        diskUsageBytes = VoiceModelPack.directorySizeBytes(rootDirectory)
    }

    /// Downloads and installs a Rewrite Model Pack with SHA-256 verification and atomic promotion.
    public func downloadPack(
        _ spec: RewriteModelPackSpec,
        from customURL: URL? = nil,
        expectedSha256: String? = nil
    ) {
        guard downloadTask == nil else { return }
        downloadErrorMessage = nil
        downloadFraction = 0.0
        downloadProgressMessage = "正在连接下载源获取 \(spec.shortName)…"

        let targetURL = customURL ?? URL(string: spec.defaultDownloadURL)
        guard let archiveURL = targetURL else {
            downloadProgressMessage = nil
            downloadFraction = nil
            downloadErrorMessage = "无效的改写模型下载地址。"
            return
        }

        let rootDir = rootDirectory
        let destDir = packDirectory(for: spec.id)

        downloadTask = Task { [weak self] in
            guard let self else { return }
            self.shutdownWorker()
            do {
                try await Self.performVerifiedDownload(
                    archiveURL: archiveURL,
                    spec: spec,
                    expectedSha256: expectedSha256,
                    rootDirectory: rootDir,
                    destinationDirectory: destDir
                ) { msg, frac in
                    await MainActor.run {
                        self.downloadProgressMessage = msg
                        self.downloadFraction = frac
                    }
                }
                if spec.id == RewriteModelPackSpec.qwen3_1_7b.id {
                    await MainActor.run {
                        self.downloadProgressMessage = "正在同步 15 MB 改写专用 LoRA 增强包…"
                        self.downloadFraction = nil
                    }
                    await self.syncRewriteLoraOverlayIfNeeded(force: true)
                }
            } catch {
                if !Task.isCancelled {
                    self.downloadErrorMessage = error.localizedDescription
                }
            }
            self.refreshInstalledState()
            self.downloadProgressMessage = nil
            self.downloadFraction = nil
            self.downloadTask = nil
        }
    }

    private struct RewriteLoraManifest: Decodable {
        let rewrite_lora_version: String?
        let rewrite_lora_url: String?
        let rewrite_lora_sha256: String?
        let rewrite_lora_bytes: UInt64?
    }

    /// Automatically fetches and SHA-256-verifies the distilled Rank-16 Rewrite LoRA overlay
    /// (`rewrite_lora.safetensors` + `rewrite_lora_config.json`, `~15 MB`) into an installed
    /// `qwen3-1.7b-instruct-4bit-g64` pack directory (`Wave 6`, Gate-5 winner).
    public func syncRewriteLoraOverlayIfNeeded(force: Bool = false) async {
        let packDir = packDirectory(for: RewriteModelPackSpec.qwen3_1_7b.id)
        guard Self.isValidRewriteModelDirectory(packDir) else { return }

        let manifestURL = URL(string: "https://tyrchen.github.io/chime/releases-manifest.json")!
        var req = URLRequest(url: manifestURL)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.timeoutInterval = 15
        guard let (data, resp) = try? await URLSession.shared.data(for: req),
              let http = resp as? HTTPURLResponse,
              (200..<300).contains(http.statusCode),
              let manifest = try? JSONDecoder().decode(RewriteLoraManifest.self, from: data),
              let version = manifest.rewrite_lora_version, !version.isEmpty,
              let urlStr = manifest.rewrite_lora_url, let url = URL(string: urlStr),
              let expectedSha = manifest.rewrite_lora_sha256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !expectedSha.isEmpty
        else {
            return
        }

        let loraFile = packDir.appendingPathComponent("rewrite_lora.safetensors")
        let markerFile = packDir.appendingPathComponent(".rewrite_lora_version")
        let installedVersion = (try? String(contentsOf: markerFile, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !force, FileManager.default.fileExists(atPath: loraFile.path), installedVersion == version {
            return
        }

        let rootDir = rootDirectory
        let installed: Bool = await Task.detached(priority: .utility) {
            let fm = FileManager.default
            let tmpZip = rootDir.appendingPathComponent(".lora-\(UUID().uuidString).zip")
            let staging = rootDir.appendingPathComponent(".lora-extract-\(UUID().uuidString)", isDirectory: true)
            defer {
                try? fm.removeItem(at: tmpZip)
                try? fm.removeItem(at: staging)
            }
            do {
                let dlResp = try await ChimeProgressDownloader.download(
                    from: url,
                    to: tmpZip,
                    fallbackTotalBytes: manifest.rewrite_lora_bytes ?? 16_000_000,
                    timeoutSeconds: 300
                ) { _, _ in }
                guard let dlHttp = dlResp as? HTTPURLResponse, (200..<300).contains(dlHttp.statusCode) else {
                    return false
                }
                let actualSha = try Self.sha256Hex(of: tmpZip)
                guard actualSha == expectedSha else {
                    rewriteLog.error("rewrite LoRA SHA-256 mismatch: expected \(expectedSha, privacy: .public), got \(actualSha, privacy: .public)")
                    return false
                }
                try fm.createDirectory(at: staging, withIntermediateDirectories: true)
                let ditto = Process()
                ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
                ditto.arguments = ["-x", "-k", tmpZip.path, staging.path]
                try ditto.run()
                ditto.waitUntilExit()
                guard ditto.terminationStatus == 0 else { return false }

                let srcWeights = staging.appendingPathComponent("rewrite_lora.safetensors")
                let srcConfig = staging.appendingPathComponent("rewrite_lora_config.json")
                guard fm.fileExists(atPath: srcWeights.path), fm.fileExists(atPath: srcConfig.path) else {
                    return false
                }

                for name in ["rewrite_lora.safetensors", "rewrite_lora_config.json"] {
                    let src = staging.appendingPathComponent(name)
                    let dst = packDir.appendingPathComponent(name)
                    let tmpDst = packDir.appendingPathComponent(".\(name).tmp-\(UUID().uuidString)")
                    try fm.copyItem(at: src, to: tmpDst)
                    _ = try fm.replaceItemAt(dst, withItemAt: tmpDst)
                }
                try Data(version.utf8).write(to: markerFile, options: .atomic)
                rewriteLog.info("installed distilled Rewrite LoRA v\(version, privacy: .public)")
                return true
            } catch {
                rewriteLog.error("rewrite LoRA sync failed: \(error.localizedDescription, privacy: .public)")
                return false
            }
        }.value

        if installed {
            // Restart warm worker lazily on next rewrite so the new LoRA overlay takes effect.
            if case .idle = state {
                shutdownWorker()
            }
            refreshInstalledState()
        }
    }

    public func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        downloadProgressMessage = nil
        downloadFraction = nil
        refreshInstalledState()
    }

    /// Imports an already-downloaded local Qwen3 Instruct directory atomically.
    public func importPackFromLocalDirectory(
        _ sourceDir: URL,
        packId: String = RewriteModelPackSpec.qwen3_1_7b.id
    ) throws {
        guard Self.isValidRewriteModelDirectory(sourceDir) else {
            throw NSError(
                domain: "ChimeRewrite",
                code: 10,
                userInfo: [
                    NSLocalizedDescriptionKey: "所选目录缺少必需的改写模型文件（config.json、model.safetensors / index.json 与 tokenizer 文件）。"
                ]
            )
        }
        shutdownWorker()
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let staging = rootDirectory.appendingPathComponent(".import-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: staging) }
        try fm.copyItem(at: sourceDir, to: staging)
        let dest = packDirectory(for: packId)
        if fm.fileExists(atPath: dest.path) {
            try fm.removeItem(at: dest)
        }
        try fm.moveItem(at: staging, to: dest)
        refreshInstalledState()
    }

    /// 1-click delete: stops `--rewrite-worker` immediately and removes the installed pack (or all
    /// packs when `packId == nil`) to reclaim 100% of disk space.
    public func deleteInstalledPack(_ packId: String? = nil) throws {
        cancelDownload()
        shutdownWorker()
        downloadErrorMessage = nil
        let fm = FileManager.default
        if let packId {
            let target = packDirectory(for: packId)
            if fm.fileExists(atPath: target.path) {
                try fm.removeItem(at: target)
            }
        } else if fm.fileExists(atPath: rootDirectory.path) {
            try fm.removeItem(at: rootDirectory)
        }
        refreshInstalledState()
    }

    // MARK: - Subprocess Worker Lifecycle & Streaming Requests

    /// Starts a streaming rewrite request on the isolated `Chime --rewrite-worker` subprocess.
    /// Returns the monotonic `requestId` (`0` if no rewrite model pack is installed).
    @discardableResult
    public func startRewrite(
        selectedText: String,
        instruction: String,
        followUpHistory: [RewriteFollowUpTurn] = [],
        explicitModelDir: URL? = nil
    ) -> UInt64 {
        guard let modelDir = explicitModelDir ?? installedPackDirectory() else {
            let msg = "尚未安装离线改写模型，请在偏好设置中下载 Qwen3 改写模型包。"
            state = .failed(msg)
            onError?(0, msg)
            return 0
        }

        if Self.shouldEvictVoiceWorkerBeforeRewrite() {
            onWillStartWorker?()
        }

        let conn: RewriteWorkerConnection
        if let existing = connection, existing.process.isRunning {
            conn = existing
        } else {
            guard let exeURL = Bundle.main.executableURL else {
                let msg = "无法定位 Chime 主程序路径，无法启动改写进程。"
                state = .failed(msg)
                onError?(0, msg)
                return 0
            }
            do {
                conn = try RewriteWorkerConnection(
                    executableURL: exeURL,
                    onEvent: { [weak self] event in
                        Task { @MainActor in
                            self?.handleWorkerEvent(event)
                        }
                    },
                    onExit: { [weak self] status in
                        Task { @MainActor in
                            self?.handleWorkerExit(status: status)
                        }
                    }
                )
                connection = conn
                loadedModelDir = nil
                isWorkerRunning = true
            } catch {
                let msg = "启动离线改写进程失败：\(error.localizedDescription)"
                state = .failed(msg)
                onError?(0, msg)
                return 0
            }
        }

        nextRequestSeq &+= 1
        let reqId = nextRequestSeq
        activeRequestId = reqId
        activeAccumulatedText = ""
        activeRequestStartTime = CFAbsoluteTimeGetCurrent()
        activeFirstTokenTime = nil
        state = .loadingModel

        let modelPath = modelDir.path
        if loadedModelDir != modelPath {
            if !conn.send(InboundLoadCmd(model_dir: modelPath)) {
                let msg = "向离线改写进程发送加载指令失败。"
                state = .failed(msg)
                onError?(reqId, msg)
                return reqId
            }
        }

        let cmd = InboundRewriteCmd(
            request_id: reqId,
            selected_text: selectedText,
            instruction: instruction,
            follow_up_history: followUpHistory
        )
        if !conn.send(cmd) {
            let msg = "向离线改写进程发送改写请求失败。"
            state = .failed(msg)
            onError?(reqId, msg)
        }
        return reqId
    }

    /// Cancels the currently active rewrite request without killing the warm worker.
    public func cancelActiveRewrite() {
        let reqId = activeRequestId
        guard reqId != 0 else { return }
        _ = connection?.send(InboundCancelCmd(request_id: reqId))
        state = .cancelled
        onCancelled?(reqId)
    }

    /// Gracefully shuts down `--rewrite-worker` so macOS reclaims 100% of unified memory.
    public func shutdownWorker() {
        connection?.shutdown()
        connection = nil
        loadedModelDir = nil
        isWorkerRunning = false
        if case .streaming = state {
            state = .idle
        } else if case .loadingModel = state {
            state = .idle
        }
    }

    // MARK: - Private Event Handling

    private func handleWorkerEvent(_ ev: OutboundWorkerEvent) {
        switch ev.type {
        case "ready":
            loadedModelDir = ev.model_dir
        case "delta":
            guard let reqId = ev.request_id, reqId == activeRequestId else { return }
            let chunk = ev.text ?? ""
            let tokCount = ev.tokens_generated ?? 0
            let now = CFAbsoluteTimeGetCurrent()
            if activeFirstTokenTime == nil {
                activeFirstTokenTime = now
            }
            activeAccumulatedText.append(chunk)
            let elapsed = max(0.001, now - (activeFirstTokenTime ?? activeRequestStartTime))
            let tps = tokCount > 1 ? Double(tokCount - 1) / elapsed : Double(tokCount) / max(0.001, now - activeRequestStartTime)
            state = .streaming(text: activeAccumulatedText, tokensGenerated: tokCount, tokensPerSecond: tps)
            onDelta?(reqId, activeAccumulatedText, tokCount, tps)
        case "done":
            guard let reqId = ev.request_id, reqId == activeRequestId else { return }
            let finalText = ev.final_text ?? activeAccumulatedText
            let stats = RewriteCompletionStats(
                finalText: finalText,
                tokensGenerated: ev.tokens_generated ?? 0,
                ttftMs: ev.ttft_ms ?? 0,
                totalMs: ev.total_ms ?? 0
            )
            activeAccumulatedText = finalText
            state = .completed(stats)
            onDone?(reqId, stats)
        case "cancelled":
            guard let reqId = ev.request_id, reqId == activeRequestId else { return }
            state = .cancelled
            onCancelled?(reqId)
        case "error":
            let reqId = ev.request_id ?? 0
            let msg = ev.message ?? "离线改写执行失败"
            if reqId == 0 || reqId == activeRequestId {
                state = .failed(msg)
                onError?(reqId, msg)
            }
        default:
            rewriteLog.debug("ignored unknown rewrite worker event: \(ev.type, privacy: .public)")
        }
    }

    private func handleWorkerExit(status: Int32) {
        connection = nil
        loadedModelDir = nil
        isWorkerRunning = false
        switch state {
        case .loadingModel, .streaming:
            let msg = "离线改写进程已退出（状态码 \(status)）。"
            state = .failed(msg)
            onError?(activeRequestId, msg)
        default:
            break
        }
    }

    // MARK: - Private Download & SHA-256 Verification

    private nonisolated static func performVerifiedDownload(
        archiveURL: URL,
        spec: RewriteModelPackSpec,
        expectedSha256: String?,
        rootDirectory: URL,
        destinationDirectory: URL,
        progress: @escaping @Sendable (String, Double?) async -> Void
    ) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)

        let tmpZip = rootDirectory.appendingPathComponent(".download-\(UUID().uuidString).zip")
        defer { try? fm.removeItem(at: tmpZip) }

        let response = try await ChimeProgressDownloader.download(
            from: archiveURL,
            to: tmpZip,
            fallbackTotalBytes: spec.approxBytes,
            timeoutSeconds: 3600
        ) { written, total in
            let writtenMB = Double(written) / 1_000_000.0
            let msg: String
            let frac: Double?
            if total > 0 {
                let totalMB = Double(total) / 1_000_000.0
                let f = min(1.0, max(0.0, Double(written) / Double(total)))
                let pct = Int((f * 100.0).rounded())
                msg = String(format: "正在下载 %@：%.1f / %.1f MB (%d%%)", spec.shortName, writtenMB, totalMB, pct)
                frac = f
            } else {
                msg = String(format: "正在下载 %@：%.1f MB…", spec.shortName, writtenMB)
                frac = nil
            }
            Task { await progress(msg, frac) }
        }

        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw NSError(
                domain: "ChimeRewrite",
                code: 11,
                userInfo: [NSLocalizedDescriptionKey: "改写模型下载失败（HTTP \(status)），请稍后重试。"]
            )
        }
        try Task.checkCancellation()

        if let expected = expectedSha256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !expected.isEmpty
        {
            await progress("下载完成，正在校验 SHA-256 完整性签名…", nil)
            let actual = try sha256Hex(of: tmpZip)
            guard actual == expected else {
                throw NSError(
                    domain: "ChimeRewrite",
                    code: 12,
                    userInfo: [NSLocalizedDescriptionKey: "安全拦截：改写模型 SHA-256 校验失败，已中止安装。"]
                )
            }
        }
        try Task.checkCancellation()

        let staging = rootDirectory.appendingPathComponent(".partial-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        await progress("校验通过，正在解压 \(spec.shortName)…", nil)
        let ditto = Process()
        ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        ditto.arguments = ["-x", "-k", tmpZip.path, staging.path]
        try ditto.run()
        ditto.waitUntilExit()
        guard ditto.terminationStatus == 0 else {
            throw NSError(
                domain: "ChimeRewrite",
                code: 13,
                userInfo: [NSLocalizedDescriptionKey: "解压改写模型归档失败。"]
            )
        }
        try Task.checkCancellation()

        let candidateDir: URL
        if isValidRewriteModelDirectory(staging) {
            candidateDir = staging
        } else if let nested = (try? fm.contentsOfDirectory(
            at: staging,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ))?.first(where: { isValidRewriteModelDirectory($0) }) {
            candidateDir = nested
        } else {
            throw NSError(
                domain: "ChimeRewrite",
                code: 14,
                userInfo: [NSLocalizedDescriptionKey: "改写模型压缩包不完整，缺少 config.json / 权重 / tokenizer 文件。"]
            )
        }

        if fm.fileExists(atPath: destinationDirectory.path) {
            try fm.removeItem(at: destinationDirectory)
        }
        try fm.moveItem(at: candidateDir, to: destinationDirectory)
    }

    private nonisolated static func sha256Hex(of fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 1_048_576) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Deterministic Intent Helpers (Swift mirror of `crates/rewrite/src/intent.rs`)

    private nonisolated static func normalizeUtterance(_ raw: String) -> String {
        let trimSet = CharacterSet.whitespacesAndNewlines
            .union(CharacterSet(charactersIn: "。，！？；：.,!?;:"))
        return raw.trimmingCharacters(in: trimSet)
    }

    private nonisolated static func stripChinesePolitePrefix(_ input: String) -> String {
        var s = input
        let prefixes = ["请你", "请", "麻烦你", "麻烦", "能不能", "可以", "能否", "先", "直接"]
        while true {
            let before = s
            for p in prefixes where s.hasPrefix(p) {
                s = String(s.dropFirst(p.count)).trimmingCharacters(in: .whitespaces)
            }
            if s == before { return s }
        }
    }

    private nonisolated static func isChineseImperative(_ utterance: String) -> Bool {
        let s = stripChinesePolitePrefix(utterance)
        guard !s.isEmpty else { return false }

        if s.hasPrefix("把") {
            let afterBa = String(s.dropFirst())
            if let rest = stripChineseSelectionPronoun(afterBa) {
                let verbs = [
                    "改", "翻", "转", "总结", "润色", "精简", "扩写", "缩写", "简化", "整理",
                    "修", "格式化", "换", "重写", "优化", "压缩", "拆", "合并", "提炼", "提取",
                    "纠正", "校对", "调整", "变", "写得", "说得", "弄成", "做成", "排"
                ]
                if verbs.contains(where: { rest.hasPrefix($0) }) { return true }
            }
        }

        let directPrefixes = [
            "翻译成", "翻译为", "翻译一下", "翻成", "译成", "译为",
            "改成", "改为", "改写成", "改写为", "改写一下", "改写",
            "重写成", "重写为", "重写一下", "重写",
            "转成", "转为", "转换成", "转换为", "换成",
            "写得更", "说得更", "改得更"
        ]
        if directPrefixes.contains(where: { s.hasPrefix($0) }) { return true }

        let bareVerbs: Set<String> = ["翻译", "润色", "精简", "总结", "扩写", "缩写", "简化", "整理", "格式化", "校对", "纠错"]
        if bareVerbs.contains(s) { return true }

        for helper in ["帮我", "给我", "帮忙"] where s.hasPrefix(helper) {
            let rest = String(s.dropFirst(helper.count)).trimmingCharacters(in: .whitespaces)
            let actions = [
                "把", "改", "润色", "翻译", "翻成", "总结", "精简", "扩写", "缩写", "简化",
                "修", "整理", "格式化", "重写", "优化", "校对", "纠正", "纠错", "提炼",
                "转", "换", "用", "压缩"
            ]
            if actions.contains(where: { rest.hasPrefix($0) }) { return true }
        }

        if s.hasPrefix("用") {
            let rest = String(s.dropFirst())
            let restLower = rest.lowercased()
            let zhStyles = [
                "英文", "英语", "中文", "汉语", "日语", "日文", "法语", "法文", "德语", "德文",
                "韩语", "韩文", "西班牙语", "更正式", "更口语", "更简洁", "更专业", "更礼貌",
                "更委婉", "更自然", "更地道", "更学术", "正式", "口语", "书面", "专业", "简洁",
                "列表", "要点", "表格", "项目符号", "分点"
            ]
            let enStyles = ["markdown", "json", "yaml", "toml", "html", "bullet", "english", "chinese"]
            if zhStyles.contains(where: { rest.hasPrefix($0) }) || enStyles.contains(where: { restLower.hasPrefix($0) }) {
                return true
            }
        }

        let standalonePrefixes = [
            "总结一下", "总结成", "总结为", "总结出", "总结提炼",
            "润色一下", "润色成", "润色为",
            "精简一下", "精简成", "精简为",
            "扩写一下", "扩写成", "扩写为",
            "缩写一下", "缩写成", "缩写为",
            "简化一下", "简化成", "简化为",
            "整理一下", "整理成", "整理为",
            "格式化一下", "格式化成", "格式化为",
            "提炼一下", "提炼成", "提炼为",
            "优化一下", "校对一下"
        ]
        if standalonePrefixes.contains(where: { s.hasPrefix($0) }) { return true }

        for fixPrefix in ["修一下", "修改", "修正", "改一下", "改正", "纠正", "修"] where s.hasPrefix(fixPrefix) {
            var rest = String(s.dropFirst(fixPrefix.count))
            if rest.hasPrefix("一下") { rest = String(rest.dropFirst(2)) }
            rest = rest.trimmingCharacters(in: .whitespaces)
            let targets = ["语法", "拼写", "错别字", "错字", "标点", "语病", "格式", "排版", "错误"]
            if targets.contains(where: { rest.hasPrefix($0) }) { return true }
        }

        return false
    }

    private nonisolated static func stripChineseSelectionPronoun(_ afterBa: String) -> String? {
        if afterBa.hasPrefix("这") {
            let afterZhe = String(afterBa.dropFirst())
            let classifiers = [
                "一段", "一句", "一些", "一个", "一篇", "一块", "一行",
                "段话", "句话", "段文字", "段内容", "部分",
                "段", "句", "些", "个", "篇", "块", "行", "话", "里"
            ]
            for c in classifiers where afterZhe.hasPrefix(c) {
                return String(afterZhe.dropFirst(c.count)).trimmingCharacters(in: .whitespaces)
            }
            return afterZhe.trimmingCharacters(in: .whitespaces)
        }
        for pron in ["它", "上面", "下面", "选中部分", "选中内容", "选中的", "原文", "内容"] where afterBa.hasPrefix(pron) {
            return String(afterBa.dropFirst(pron.count)).trimmingCharacters(in: .whitespaces)
        }
        return nil
    }

    private nonisolated static func isEnglishImperative(_ utterance: String) -> Bool {
        var s = utterance.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        for prefix in ["please ", "can you please ", "could you please ", "can you ", "could you ", "would you ", "help me "] {
            if s.hasPrefix(prefix) {
                s = String(s.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
            }
        }
        guard !s.isEmpty else { return false }

        let verbs = [
            "translate", "rewrite", "summarize", "summarise", "polish",
            "shorten", "expand", "rephrase", "paraphrase", "proofread",
            "simplify", "condense"
        ]
        if verbs.contains(where: { s == $0 || s.hasPrefix("\($0) ") }) { return true }

        if s.hasPrefix("make ") {
            let rest = String(s.dropFirst(5))
            if ["this ", "it ", "these ", "the text ", "this sentence ", "this paragraph "].contains(where: { rest.hasPrefix($0) }) {
                return true
            }
        }
        if s.hasPrefix("fix ") {
            var rest = String(s.dropFirst(4))
            if rest.hasPrefix("the ") { rest = String(rest.dropFirst(4)) }
            let targets = ["grammar", "spelling", "typo", "typos", "punctuation", "formatting", "errors", "mistakes", "this", "it", "all "]
            if targets.contains(where: { rest.hasPrefix($0) }) { return true }
        }
        if s.hasPrefix("convert ") {
            let rest = String(s.dropFirst(8))
            if ["this to ", "this into ", "it to ", "it into ", "these to ", "these into ", "to ", "into "].contains(where: { rest.hasPrefix($0) }) {
                return true
            }
        }
        if s.hasPrefix("turn ") {
            let rest = String(s.dropFirst(5))
            if ["this into ", "it into ", "these into "].contains(where: { rest.hasPrefix($0) }) {
                return true
            }
        }
        if s.hasPrefix("format ") {
            let rest = String(s.dropFirst(7))
            if ["this", "it", "as ", "to ", "into "].contains(where: { rest.hasPrefix($0) }) {
                return true
            }
        }
        return false
    }
}
