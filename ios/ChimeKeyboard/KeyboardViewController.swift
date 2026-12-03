import UIKit

/// Pure UIKit `UIInputViewController` for `ChimeKeyboard.appex` (`DES-359 §4`).
///
/// Architectural invariants:
/// - **Strictly zero SwiftUI** (keeps Dirty RSS <= 28 MB, well below the 60 MB iOS Jetsam cliff).
/// - **Works 100% offline WITHOUT Allow Full Access** (bundled `core.imedict` + pure Rust
///   `ChimeIME.xcframework` with zero MLX/Metal).
/// - **Secure-field protection**: hides/disables mic and bypasses learning whenever
///   `textDocumentProxy.isSecureTextEntry == true`.
/// - **Atomic voice handoff**: consumes `voice-handoff.json` from `group.app.tyrchen.chime` on
///   `viewWillAppear` and Darwin Notification `group.app.tyrchen.chime.voiceReady`.
@MainActor
final class KeyboardViewController: UIInputViewController {
    private var engineBridge: ChimeEngineBridge?
    private var settings: ChimeSharedSettings = ChimeSharedSettings.load()
    private var lastResponse: ChimeEngineResponse = .empty
    private var isGridExpanded: Bool = false

    private let candidateBar = CandidateBarView()
    private let qwertyView = QwertyKeyboardView()
    private let gridOverlay = CandidateGridOverlayView()
    private let inlineVoiceOverlay = InlineVoiceOverlayView()
    private var heightConstraint: NSLayoutConstraint?

    private var voiceReadyObserver: ChimeDarwinNotifier?
    private var voiceBgStateObserver: ChimeDarwinNotifier?
    private var settingsObserver: ChimeDarwinNotifier?
    private var habitsSyncedObserver: ChimeDarwinNotifier?
    private var lastSyncedContext: String = ""
    private var lastReturnKeyType: UIReturnKeyType?
    private var microRerankGen: UInt64 = 0
    private var microRerankWork: DispatchWorkItem?
    private var microRerankedEngineIndices: [Int]?
    private var hadBackspaceDuringComposition: Bool = false

    override func viewDidLoad() {
        super.viewDidLoad()
        setupKeyboardHierarchy()
        wireCallbacks()
        installDarwinObservers()

        // Never touch `textDocumentProxy.documentIdentifier` in `viewDidLoad()`: iOS may return
        // `nil` before the host text field attaches, causing `UUID._unconditionallyBridgeFromObjectiveC`
        // to trap and crash the keyboard extension on launch!
        engineBridge = ChimeEngineBridge(appBundleID: "ios.keyboard")
        applyCurrentSettings()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        refreshSettingsFromSharedContainer()
        qwertyView.needsGlobeKey = needsInputModeSwitchKey
        syncSurroundingContext()
        updateReturnKeyAppearance()
        consumePendingVoiceHandoffIfSafe()
        refreshUI()
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        flushMarkedPreeditIfNeeded()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        updateReturnKeyAppearance()
        if isSecureTextField {
            cancelPendingMicroRerank()
            engineBridge?.resetSession()
            lastResponse = .empty
            lastSyncedContext = ""
            hadBackspaceDuringComposition = false
            qwertyView.discardPendingTouchSamples()
            qwertyView.validNextKeyMask = 0
            isGridExpanded = false
            gridOverlay.isHidden = true
            refreshUI()
        } else if lastResponse.preeditText.isEmpty {
            // Only query host app surrounding context over XPC when idle, avoiding per-keystroke
            // cross-process round-trips during active Pinyin composition.
            syncSurroundingContext()
            refreshUI()
        }
    }

    override func didReceiveMemoryWarning() {
        super.didReceiveMemoryWarning()
        // Immediately drop transient caches, CoreML ANE model & trim SQLite page cache to stay well under Jetsam.
        cancelPendingMicroRerank()
        CoreMLMicroReranker.shared.handleMemoryWarning()
        engineBridge?.handleMemoryWarning()
        candidateBar.trimTransientCaches()
        if isGridExpanded {
            isGridExpanded = false
            gridOverlay.isHidden = true
        }
    }

    private var isSecureTextField: Bool {
        textDocumentProxy.isSecureTextEntry == true
    }

    private func setupKeyboardHierarchy() {
        guard let root = inputView ?? view else { return }

        let totalHeight: CGFloat = 274
        let hc = root.heightAnchor.constraint(equalToConstant: totalHeight)
        hc.priority = .defaultHigh
        hc.isActive = true
        heightConstraint = hc

        candidateBar.translatesAutoresizingMaskIntoConstraints = false
        qwertyView.translatesAutoresizingMaskIntoConstraints = false
        gridOverlay.translatesAutoresizingMaskIntoConstraints = false
        gridOverlay.isHidden = true
        inlineVoiceOverlay.translatesAutoresizingMaskIntoConstraints = false
        inlineVoiceOverlay.isHidden = true

        root.addSubview(candidateBar)
        root.addSubview(qwertyView)
        root.addSubview(gridOverlay)
        root.addSubview(inlineVoiceOverlay)

        NSLayoutConstraint.activate([
            candidateBar.topAnchor.constraint(equalTo: root.topAnchor),
            candidateBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            candidateBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            candidateBar.heightAnchor.constraint(equalToConstant: 52),

            qwertyView.topAnchor.constraint(equalTo: candidateBar.bottomAnchor),
            qwertyView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            qwertyView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            qwertyView.bottomAnchor.constraint(equalTo: root.bottomAnchor),

            gridOverlay.topAnchor.constraint(equalTo: candidateBar.bottomAnchor),
            gridOverlay.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            gridOverlay.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            gridOverlay.bottomAnchor.constraint(equalTo: root.bottomAnchor),

            inlineVoiceOverlay.topAnchor.constraint(equalTo: candidateBar.bottomAnchor),
            inlineVoiceOverlay.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            inlineVoiceOverlay.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            inlineVoiceOverlay.bottomAnchor.constraint(equalTo: root.bottomAnchor),
        ])
    }

    private func wireCallbacks() {
        candidateBar.onSelectCandidate = { [weak self] idx in
            self?.selectCandidate(at: idx)
        }
        candidateBar.onAcceptGhost = { [weak self] in
            self?.acceptGhostSuggestion()
        }
        candidateBar.onToggleExpandGrid = { [weak self] in
            self?.toggleCandidateGrid()
        }
        candidateBar.onToggleEnglish = { [weak self] in
            self?.toggleEnglishMode()
        }
        candidateBar.onTogglePunctuation = { [weak self] in
            self?.togglePunctuation()
        }
        candidateBar.onRequestVoiceDictation = { [weak self] in
            self?.launchHostVoiceDictation()
        }
        candidateBar.onDismissKeyboard = { [weak self] in
            self?.dismissKeyboard()
        }

        gridOverlay.onSelectCandidate = { [weak self] idx in
            self?.selectCandidate(at: idx)
        }
        gridOverlay.onLoadMore = { [weak self] in
            self?.advanceCandidatePage()
        }
        gridOverlay.onCollapse = { [weak self] in
            self?.setGridExpanded(false)
        }

        inlineVoiceOverlay.onStopAndTranscribe = {
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgStopNotificationName)
        }
        inlineVoiceOverlay.onCancel = { [weak self] in
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgCancelNotificationName)
            self?.inlineVoiceOverlay.isHidden = true
        }
        inlineVoiceOverlay.onOpenFullStudio = { [weak self] in
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgCancelNotificationName)
            self?.inlineVoiceOverlay.isHidden = true
            self?.openURLViaResponderChain(ChimeAppGroup.dictateKeepaliveURL)
        }

        qwertyView.onLetterTap = { [weak self] ascii, shifted, neighbors in
            self?.handleLetterTap(ascii: ascii, shifted: shifted, neighbors: neighbors)
        }
        qwertyView.onSymbolTap = { [weak self] text in
            self?.handleSymbolTap(text)
        }
        qwertyView.onSpaceTap = { [weak self] in
            self?.handleSpaceTap()
        }
        qwertyView.onReturnTap = { [weak self] in
            self?.handleReturnTap()
        }
        qwertyView.onBackspaceTap = { [weak self] deleteWord in
            self?.handleBackspaceTap(deleteWord: deleteWord)
        }
        qwertyView.onGlobeTap = { [weak self] in
            self?.advanceToNextInputMode()
        }
        qwertyView.onToggleChineseEnglish = { [weak self] in
            self?.toggleEnglishMode()
        }
        qwertyView.onCursorSlide = { [weak self] offset in
            guard let self else { return }
            self.flushMarkedPreeditIfNeeded()
            self.textDocumentProxy.adjustTextPosition(byCharacterOffset: offset)
        }
    }

    private func installDarwinObservers() {
        voiceReadyObserver = ChimeDarwinNotifier(name: ChimeAppGroup.voiceReadyNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.inlineVoiceOverlay.isHidden = true
                self?.consumePendingVoiceHandoffIfSafe()
            }
        }
        voiceBgStateObserver = ChimeDarwinNotifier(name: ChimeAppGroup.voiceBgStateChangedNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.handleBackgroundVoiceStateUpdate()
            }
        }
        settingsObserver = ChimeDarwinNotifier(name: ChimeAppGroup.settingsChangedNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.refreshSettingsFromSharedContainer()
                self?.refreshUI()
            }
        }
        habitsSyncedObserver = ChimeDarwinNotifier(name: ChimeAppGroup.habitsSyncedNotificationName) { [weak self] in
            Task { @MainActor [weak self] in
                self?.engineBridge?.reloadUserHabits()
            }
        }
    }

    private func refreshSettingsFromSharedContainer() {
        settings = ChimeSharedSettings.load()
        applyCurrentSettings()
    }

    private func applyCurrentSettings() {
        qwertyView.hapticsEnabled = settings.hapticsEnabled
        qwertyView.isChinesePunctuation = settings.chinesePunctuation
        qwertyView.shuangpinScheme = settings.scheme
        qwertyView.reloadTouchCalibration()
        engineBridge?.applySharedSettings(settings)
    }

    private func syncSurroundingContext() {
        guard !isSecureTextField else { return }
        if let left = textDocumentProxy.documentContextBeforeInput, !left.isEmpty {
            let tail = String(left.suffix(64))
            if tail != lastSyncedContext {
                lastSyncedContext = tail
                engineBridge?.syncContext(tail)
            }
        }
    }

    private func updateReturnKeyAppearance() {
        let rkt = textDocumentProxy.returnKeyType ?? .default
        guard rkt != lastReturnKeyType else { return }
        lastReturnKeyType = rkt
        switch rkt {
        case .search, .google, .yahoo:
            qwertyView.returnKeyTitle = "搜索"
        case .send:
            qwertyView.returnKeyTitle = "发送"
        case .go:
            qwertyView.returnKeyTitle = "前往"
        case .done:
            qwertyView.returnKeyTitle = "完成"
        case .next:
            qwertyView.returnKeyTitle = "下一项"
        default:
            qwertyView.returnKeyTitle = "换行"
        }
    }

    // MARK: - Key Processing

    private func handleLetterTap(ascii: UInt8, shifted: Bool, neighbors: [ChimeTouchNeighbor]) {
        if isSecureTextField {
            let scalar = UnicodeScalar(ascii)
            textDocumentProxy.insertText(String(scalar))
            return
        }
        guard let bridge = engineBridge else { return }
        let resp = bridge.processKey(
            asciiChar: ascii,
            keyCode: 0,
            shift: shifted,
            secureInput: false,
            touchNeighbors: neighbors
        )
        applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : String(UnicodeScalar(ascii)))
    }

    private func handleSymbolTap(_ text: String) {
        if isSecureTextField {
            textDocumentProxy.insertText(text)
            return
        }
        // Single ASCII punctuation routes through engine for smart punctuation & preedit auto-commit.
        if text.utf8.count == 1, let byte = text.utf8.first, let bridge = engineBridge {
            let resp = bridge.processKey(asciiChar: byte, keyCode: 0, shift: false, secureInput: false)
            applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : text)
            return
        }
        flushMarkedPreeditIfNeeded()
        textDocumentProxy.insertText(text)
        syncSurroundingContext()
    }

    private func handleSpaceTap() {
        if isSecureTextField {
            textDocumentProxy.insertText(" ")
            return
        }
        guard let bridge = engineBridge else {
            textDocumentProxy.insertText(" ")
            return
        }
        let resp = bridge.processKey(asciiChar: 0x20, keyCode: 0x31, shift: false, secureInput: false)
        applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : " ")
    }

    private func handleReturnTap() {
        if isSecureTextField {
            textDocumentProxy.insertText("\n")
            return
        }
        guard let bridge = engineBridge else {
            textDocumentProxy.insertText("\n")
            return
        }
        let resp = bridge.processKey(asciiChar: 0x0D, keyCode: 0x24, shift: false, secureInput: false)
        applyEngineResponse(resp, fallbackInsert: resp.handled ? nil : "\n")
    }

    private func handleBackspaceTap(deleteWord: Bool) {
        hadBackspaceDuringComposition = true
        qwertyView.markBackspaceInCurrentSequence()
        if isSecureTextField {
            textDocumentProxy.deleteBackward()
            return
        }
        if !lastResponse.preeditText.isEmpty, let bridge = engineBridge {
            let resp = bridge.processKey(asciiChar: 0, keyCode: 0x33, shift: false, secureInput: false)
            applyEngineResponse(resp, fallbackInsert: nil)
            return
        }
        if deleteWord, let before = textDocumentProxy.documentContextBeforeInput, !before.isEmpty {
            let charsToDelete = countTrailingWordCharacters(in: before)
            for _ in 0..<max(1, charsToDelete) {
                textDocumentProxy.deleteBackward()
            }
        } else {
            textDocumentProxy.deleteBackward()
        }
        if let bridge = engineBridge {
            let _ = bridge.processKey(asciiChar: 0, keyCode: 0x33, shift: false, secureInput: false)
        }
    }

    private func countTrailingWordCharacters(in text: String) -> Int {
        var count = 0
        var seenNonSpace = false
        for ch in text.reversed() {
            if ch.isWhitespace {
                if seenNonSpace { break }
                count += 1
            } else {
                seenNonSpace = true
                count += 1
                // Stop after 4 CJK chars per burst so long-press delete stays controllable.
                if count >= 4 && !ch.isASCII { break }
            }
        }
        return max(1, count)
    }

    private func selectCandidate(at index: Int) {
        guard let bridge = engineBridge else { return }
        let engineIndex: Int
        if let map = microRerankedEngineIndices, index >= 0, index < map.count {
            engineIndex = map[index]
        } else {
            engineIndex = index
        }
        cancelPendingMicroRerank()
        let resp = bridge.selectCandidate(at: engineIndex)
        setGridExpanded(false)
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func acceptGhostSuggestion() {
        guard let bridge = engineBridge else { return }
        let resp = bridge.processKey(asciiChar: 0x09, keyCode: 0x30, shift: false, secureInput: false)
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func toggleEnglishMode() {
        guard let bridge = engineBridge else { return }
        let resp = bridge.toggleEnglishMode()
        setGridExpanded(false)
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func togglePunctuation() {
        guard let bridge = engineBridge else { return }
        let resp = bridge.togglePunctuation()
        qwertyView.isChinesePunctuation = resp.chinesePunctuation
        applyEngineResponse(resp, fallbackInsert: nil)
    }

    private func toggleCandidateGrid() {
        setGridExpanded(!isGridExpanded)
    }

    private func setGridExpanded(_ expanded: Bool) {
        isGridExpanded = expanded && !lastResponse.candidates.isEmpty
        gridOverlay.isHidden = !isGridExpanded
        if isGridExpanded {
            gridOverlay.update(
                candidates: lastResponse.candidates,
                hasMorePages: lastResponse.totalPages > 1
            )
        }
        refreshUI()
    }

    private func advanceCandidatePage() {
        guard let bridge = engineBridge else { return }
        let resp = bridge.nextCandidatePage()
        lastResponse = resp
        gridOverlay.update(
            candidates: resp.candidates,
            hasMorePages: resp.totalPages > 1
        )
        refreshUI()
    }

    private func applyEngineResponse(_ resp: ChimeEngineResponse, fallbackInsert: String?) {
        if resp.replacePrevChars > 0 {
            for _ in 0..<resp.replacePrevChars {
                textDocumentProxy.deleteBackward()
            }
        }
        if !resp.committedText.isEmpty {
            textDocumentProxy.insertText(resp.committedText)
            if !hadBackspaceDuringComposition && resp.replacePrevChars == 0 && !isSecureTextField {
                qwertyView.recordCleanCommitTouchSamples()
            } else {
                qwertyView.discardPendingTouchSamples()
            }
        } else if let fallback = fallbackInsert, !fallback.isEmpty {
            textDocumentProxy.insertText(fallback)
        }
        if resp.preeditText.isEmpty {
            hadBackspaceDuringComposition = false
        }
        lastResponse = resp
        microRerankedEngineIndices = nil
        updateValidNextKeyMask(for: resp)
        if resp.candidates.isEmpty && isGridExpanded {
            isGridExpanded = false
            gridOverlay.isHidden = true
        }
        refreshUI()
        scheduleMicroRerankIfEligible(for: resp)
    }

    /// Updates `qwertyView.validNextKeyMask` from the active engine preedit state (`DES-370 §1.1`).
    private func updateValidNextKeyMask(for resp: ChimeEngineResponse) {
        guard !isSecureTextField, !resp.inlineEnglishMode, !resp.preeditText.isEmpty else {
            qwertyView.validNextKeyMask = 0
            return
        }
        qwertyView.validNextKeyMask = engineBridge?.validNextPinyinKeyMask() ?? 0
    }

    private func cancelPendingMicroRerank() {
        microRerankGen &+= 1
        microRerankWork?.cancel()
        microRerankWork = nil
        microRerankedEngineIndices = nil
        CoreMLMicroReranker.shared.cancelPending()
    }

    /// Schedules an optional `45 ms` debounced Stage-2 CoreML ANE rescore over the top-6 exact
    /// candidates (`DES-370 §1.3`), preserving PM-24 WYSIWYG freeze when the grid is expanded.
    private func scheduleMicroRerankIfEligible(for resp: ChimeEngineResponse) {
        microRerankGen &+= 1
        microRerankWork?.cancel()
        microRerankWork = nil

        guard !isSecureTextField,
              !resp.inlineEnglishMode,
              !isGridExpanded,
              resp.preeditText.count >= 2,
              resp.candidates.count >= 2,
              CoreMLMicroReranker.shared.isAvailable
        else {
            CoreMLMicroReranker.shared.cancelPending()
            return
        }

        let gen = microRerankGen
        let leftContext = lastSyncedContext
        let snapshotCandidates = resp.candidates
        let topK = min(CoreMLMicroReranker.maxCandidates, snapshotCandidates.count)
        let texts = snapshotCandidates.prefix(topK).map(\.text)
        let scores = snapshotCandidates.prefix(topK).map(\.score)

        let work = DispatchWorkItem { [weak self] in
            guard let strongSelf = self else { return }
            CoreMLMicroReranker.shared.rescore(
                leftContext: leftContext,
                candidates: texts,
                stage1Scores: scores,
                generation: gen
            ) { [weak strongSelf] reorderedPrefix in
                guard let self = strongSelf,
                      self.microRerankGen == gen,
                      !self.isGridExpanded,
                      !self.isSecureTextField,
                      let reorderedPrefix,
                      reorderedPrefix.count == topK
                else { return }

                // Skip UI update if order is unchanged.
                if reorderedPrefix == Array(0..<topK) { return }

                var newCandidates: [ChimeCandidate] = []
                newCandidates.reserveCapacity(snapshotCandidates.count)
                var indexMap: [Int] = []
                indexMap.reserveCapacity(snapshotCandidates.count)

                for origIdx in reorderedPrefix {
                    newCandidates.append(snapshotCandidates[origIdx])
                    indexMap.append(origIdx)
                }
                for tailIdx in topK..<snapshotCandidates.count {
                    newCandidates.append(snapshotCandidates[tailIdx])
                    indexMap.append(tailIdx)
                }

                self.lastResponse = ChimeEngineResponse(
                    handled: resp.handled,
                    committedText: "",
                    preeditText: resp.preeditText,
                    candidates: newCandidates,
                    highlightedIndex: 0,
                    pageIndex: resp.pageIndex,
                    totalPages: resp.totalPages,
                    inlineEnglishMode: resp.inlineEnglishMode,
                    chinesePunctuation: resp.chinesePunctuation,
                    gridExpanded: resp.gridExpanded,
                    ghostText: resp.ghostText,
                    replacePrevChars: 0,
                    toastOverride: resp.toastOverride,
                    generationID: resp.generationID
                )
                self.microRerankedEngineIndices = indexMap
                self.refreshUI()
            }
        }
        microRerankWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(45), execute: work)
    }

    private func flushMarkedPreeditIfNeeded() {
        cancelPendingMicroRerank()
        guard !lastResponse.preeditText.isEmpty, let bridge = engineBridge else { return }
        let resp = bridge.commitCompositionIfActive()
        if !resp.committedText.isEmpty {
            textDocumentProxy.insertText(resp.committedText)
        }
        hadBackspaceDuringComposition = false
        qwertyView.discardPendingTouchSamples()
        qwertyView.validNextKeyMask = 0
        lastResponse = .empty
        setGridExpanded(false)
    }

    private func refreshUI() {
        qwertyView.isEnglishMode = lastResponse.inlineEnglishMode
        candidateBar.update(
            response: lastResponse,
            settings: settings,
            isSecureEntry: isSecureTextField,
            isGridExpanded: isGridExpanded,
            hasFullAccess: hasFullAccess
        )
    }

    // MARK: - Cross-Process Offline Voice Handoff (Mode A + Mode B In-Context Keepalive)

    private func launchHostVoiceDictation() {
        guard !isSecureTextField else { return }
        guard hasFullAccess else {
            candidateBar.showTransientHint("离线语音需在「设置 → 键盘 → Chime」开启允许完全访问")
            return
        }
        flushMarkedPreeditIfNeeded()
        setGridExpanded(false)

        // Mode B: if `Chime.app` background audio daemon is alive, stay right inside the host
        // app (WeChat / Notes) with zero app switching!
        if VoiceBackgroundStateStore.isBackgroundSessionAlive() {
            inlineVoiceOverlay.resetForListening()
            inlineVoiceOverlay.isHidden = false
            ChimeDarwinNotifier.post(ChimeAppGroup.voiceBgStartNotificationName)
            return
        }

        // One-time wake to activate 10-minute background keepalive + foreground Metal GPU studio.
        openURLViaResponderChain(ChimeAppGroup.dictateKeepaliveURL)
    }

    private func handleBackgroundVoiceStateUpdate() {
        guard !inlineVoiceOverlay.isHidden, let state = VoiceBackgroundStateStore.read() else { return }
        inlineVoiceOverlay.apply(state: state)
        if state.phase == .standby || state.phase == .inactive {
            inlineVoiceOverlay.isHidden = true
        }
    }

    private func consumePendingVoiceHandoffIfSafe() {
        guard !isSecureTextField, hasFullAccess else { return }
        guard let payload = VoiceHandoffStore.consumePending() else { return }
        textDocumentProxy.insertText(payload.finalText)
        engineBridge?.recordVoiceCommit(payload.finalText)
        syncSurroundingContext()
    }

    /// Standard documented iOS App Extension responder-chain URL handoff to open `chime://dictate`
    /// inside host `Chime.app` without referencing unavailable `UIApplication.shared`.
    ///
    /// Strictly targets `UIApplication` (skipping `UIScene`, whose `openURL:options:completionHandler:`
    /// expects `UISceneOpenExternalURLOptions` rather than `NSDictionary` and throws
    /// `NSInvalidArgumentException` if passed a dictionary!).
    private func openURLViaResponderChain(_ url: URL) {
        let modernSelector = NSSelectorFromString("openURL:options:completionHandler:")
        let legacySelector = NSSelectorFromString("openURL:")
        typealias ModernOpenIMP = @convention(c) (AnyObject, Selector, NSURL, NSDictionary, AnyObject?) -> Void

        var responder: UIResponder? = self
        while let current = responder {
            if let application = current as? UIApplication {
                if application.responds(to: modernSelector),
                   let method = class_getInstanceMethod(type(of: application), modernSelector)
                {
                    let imp = method_getImplementation(method)
                    let fn = unsafeBitCast(imp, to: ModernOpenIMP.self)
                    fn(application, modernSelector, url as NSURL, NSDictionary(), nil)
                    return
                }
                if application.responds(to: legacySelector) {
                    _ = application.perform(legacySelector, with: url)
                    return
                }
            }
            responder = current.next
        }
    }
}
