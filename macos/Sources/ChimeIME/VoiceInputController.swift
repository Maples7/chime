import AppKit
import AVFoundation
import Carbon
import CChimeFFI
import Foundation
import InputMethodKit
import os

private let voiceLog = Logger(subsystem: "app.tyrchen.inputmethod.Chime", category: "voice")

/// Pure matcher for hold-to-talk modifier keys, handling stripped device bits from IMK IPC.
public struct VoiceHotkeySpec: Sendable, Equatable {
    public let keyCodes: [UInt16]
    public let flag: NSEvent.ModifierFlags
    public let deviceMask: UInt
    public let label: String

    public static let allDeviceMasks: UInt = 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x2000
    public static let chordModifiers: NSEvent.ModifierFlags = [.shift, .control, .option, .command, .function]

    public static func spec(for hotkey: String) -> VoiceHotkeySpec {
        switch hotkey {
        case "left_option":
            VoiceHotkeySpec(keyCodes: [0x3A], flag: .option, deviceMask: 0x20, label: "左 ⌥")
        case "any_option":
            VoiceHotkeySpec(keyCodes: [0x3A, 0x3D], flag: .option, deviceMask: 0x20 | 0x40, label: "⌥")
        case "right_command":
            VoiceHotkeySpec(keyCodes: [0x36], flag: .command, deviceMask: 0x10, label: "右 ⌘")
        case "right_control":
            VoiceHotkeySpec(keyCodes: [0x3E], flag: .control, deviceMask: 0x2000, label: "右 ⌃")
        case "fn":
            VoiceHotkeySpec(keyCodes: [0x3F], flag: .function, deviceMask: 0, label: "Fn")
        default:
            VoiceHotkeySpec(keyCodes: [0x3D], flag: .option, deviceMask: 0x40, label: "右 ⌥")
        }
    }

    /// Evaluates whether this hotkey is currently pressed using event flags, optional hardware
    /// fallback flags (when IMK strips low NX device bits), and the `keyCode`.
    public func isDown(
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags,
        hardwareRawFlags: UInt = 0,
        previousDown: Bool = false
    ) -> Bool {
        guard flags.contains(flag) else { return false }
        let raw = flags.rawValue
        let effectiveDeviceBits: UInt = if (raw & Self.allDeviceMasks) != 0 {
            raw & Self.allDeviceMasks
        } else {
            hardwareRawFlags & Self.allDeviceMasks
        }
        if deviceMask != 0 && effectiveDeviceBits != 0 {
            return (effectiveDeviceBits & deviceMask) != 0
        }
        if keyCodes.contains(keyCode) {
            return true
        }
        if deviceMask == (0x20 | 0x40) || deviceMask == 0 {
            return true
        }
        return previousDown
    }

    public func hasOtherChordModifiers(_ flags: NSEvent.ModifierFlags) -> Bool {
        !flags.intersection(Self.chordModifiers.subtracting(flag)).isEmpty
    }
}

/// Decoded JSON snapshot from `chime_voice_snapshot`.
struct VoiceSnapshotDTO: Decodable {
    let state: String
    let text: String
    let level: Float
    let elapsed_ms: UInt64
    let busy: Bool
    let error: String?
    let limit_reached: Bool
    let commit_chunks: [String]?
}

/// Extracts mono `f32` PCM from any hardware audio format (1..N channels, float32/int16/int32,
/// interleaved or planar) and resamples cleanly to `16 kHz` with boxcar anti-aliasing.
///
/// Avoids `AVAudioConverter` channel-layout pitfalls on multi-channel USB/Studio Display mics and
/// Bluetooth HFP sample-rate switches.
public enum VoiceAudioResampler {
    /// Downmixes and resamples `samples` (mono `f32` at `sourceRate`) to `targetRate`.
    public static func resampleMono(
        _ mono: [Float],
        sourceRate: Double,
        targetRate: Double = 16_000
    ) -> [Float] {
        guard !mono.isEmpty, sourceRate.isFinite, sourceRate > 0, targetRate.isFinite, targetRate > 0 else {
            return []
        }
        if abs(sourceRate - targetRate) < 1.0 {
            return mono
        }
        let ratio = sourceRate / targetRate
        let outCount = Int((Double(mono.count) / ratio).rounded(.down))
        guard outCount > 0 else { return [] }

        var out = [Float]()
        out.reserveCapacity(outCount)
        if ratio > 1.25 {
            // Boxcar anti-aliased decimation (e.g. 48 kHz -> 16 kHz averages 3 source samples).
            for i in 0..<outCount {
                let start = Int(floor(Double(i) * ratio))
                let end = min(mono.count, max(start + 1, Int(ceil(Double(i + 1) * ratio))))
                var sum: Float = 0
                for j in start..<end {
                    sum += mono[j]
                }
                out.append(sum / Float(end - start))
            }
        } else {
            let maxIdx = mono.count - 1
            for i in 0..<outCount {
                let pos = Double(i) * ratio
                let idx = min(maxIdx, Int(pos))
                let next = min(maxIdx, idx + 1)
                let frac = Float(pos - Double(idx))
                out.append(mono[idx] * (1 - frac) + mono[next] * frac)
            }
        }
        return out
    }

    static func extractMonoFloat(_ buffer: AVAudioPCMBuffer) -> [Float] {
        let frames = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard frames > 0, channels > 0 else { return [] }

        var mono = [Float](repeating: 0, count: frames)
        let invCh = 1.0 / Float(channels)
        let interleaved = buffer.format.isInterleaved

        if let floatData = buffer.floatChannelData {
            if interleaved {
                let ptr = floatData[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += ptr[base + c]
                    }
                    mono[i] = acc * invCh
                }
            } else {
                for c in 0..<channels {
                    let ch = floatData[c]
                    for i in 0..<frames {
                        mono[i] += ch[i] * invCh
                    }
                }
            }
            return mono
        }

        if let i16Data = buffer.int16ChannelData {
            let scale = invCh / 32768.0
            if interleaved {
                let ptr = i16Data[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += Float(ptr[base + c])
                    }
                    mono[i] = acc * scale
                }
            } else {
                for c in 0..<channels {
                    let ch = i16Data[c]
                    for i in 0..<frames {
                        mono[i] += Float(ch[i]) * scale
                    }
                }
            }
            return mono
        }

        if let i32Data = buffer.int32ChannelData {
            let scale = invCh / 2_147_483_648.0
            if interleaved {
                let ptr = i32Data[0]
                for i in 0..<frames {
                    var acc: Float = 0
                    let base = i * channels
                    for c in 0..<channels {
                        acc += Float(ptr[base + c])
                    }
                    mono[i] = acc * scale
                }
            } else {
                for c in 0..<channels {
                    let ch = i32Data[c]
                    for i in 0..<frames {
                        mono[i] += Float(ch[i]) * scale
                    }
                }
            }
            return mono
        }

        return []
    }
}

/// Resamples realtime microphone buffers to `16 kHz` mono `f32` and either buffers pre-roll audio
/// during hold-to-talk arming (`t = 0 ms`) or streams directly to Rust without blocking.
private final class VoicePCMSink: @unchecked Sendable {
    private static let maxPreRollSamples = 16_000 // 1.0 s safety cap
    private let lock = NSLock()
    private var targetHandle: OpaquePointer?
    private var preRoll: [Float] = []

    init(handle: OpaquePointer?) {
        self.targetHandle = handle
        if handle == nil {
            self.preRoll.reserveCapacity(4_096)
        }
    }

    func consume(_ buffer: AVAudioPCMBuffer) {
        let rate = buffer.format.sampleRate
        guard rate.isFinite, rate > 0, buffer.frameLength > 0 else { return }
        let mono = VoiceAudioResampler.extractMonoFloat(buffer)
        let resampled = VoiceAudioResampler.resampleMono(
            mono,
            sourceRate: rate,
            targetRate: ChimeVoiceController.sampleRate
        )
        guard !resampled.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }
        if let handle = targetHandle {
            Self.push(resampled, to: handle)
        } else {
            preRoll.append(contentsOf: resampled)
            if preRoll.count > Self.maxPreRollSamples {
                preRoll.removeFirst(preRoll.count - Self.maxPreRollSamples)
            }
        }
    }

    /// Promotes a pre-rolling sink into live streaming, flushing every sample captured since key-down
    /// in strict FIFO order so the first spoken syllable is never clipped.
    func promote(to handle: OpaquePointer) {
        lock.lock()
        defer { lock.unlock() }
        if !preRoll.isEmpty {
            Self.push(preRoll, to: handle)
            preRoll.removeAll(keepingCapacity: false)
        }
        targetHandle = handle
    }

    func invalidate() {
        lock.lock()
        defer { lock.unlock() }
        targetHandle = nil
        preRoll.removeAll(keepingCapacity: false)
    }

    private static func push(_ samples: [Float], to handle: OpaquePointer) {
        samples.withUnsafeBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            chime_voice_push_pcm(handle, base, ptr.count)
        }
    }

    nonisolated static func makeTapBlock(_ sink: VoicePCMSink) -> AVAudioNodeTapBlock {
        { buffer, _ in sink.consume(buffer) }
    }
}

private enum VoiceCaptureError: LocalizedError {
    case noInputDevice
    case objcException(String)

    var errorDescription: String? {
        switch self {
        case .noInputDevice: "没有可用的麦克风输入设备"
        case .objcException(let reason): reason
        }
    }
}

/// Owns a fresh `AVAudioEngine` per recording so AirPods / USB mic switches are picked up cleanly,
/// with Objective-C `@try/@catch` guards so hardware audio faults never crash the IME daemon.
@MainActor
private final class VoiceAudioCapture {
    private var engine: AVAudioEngine?
    private var activeSink: VoicePCMSink?

    /// Starts microphone capture immediately on hotkey-down into an in-memory pre-roll buffer so
    /// CoreAudio spin-up overlaps with the hold threshold and the first syllable is never clipped.
    func startPreRoll() throws {
        try startEngine(handle: nil)
    }

    /// Promotes an active pre-roll capture seamlessly into live streaming (flushing buffered audio),
    /// or starts a fresh capture when pre-roll was not active.
    func promoteOrStart(handle: OpaquePointer) throws {
        if engine != nil, let sink = activeSink {
            sink.promote(to: handle)
            return
        }
        try startEngine(handle: handle)
    }

    private func startEngine(handle: OpaquePointer?) throws {
        stop()
        guard AVCaptureDevice.default(for: .audio) != nil else {
            throw VoiceCaptureError.noInputDevice
        }

        let engine = AVAudioEngine()
        let sink = VoicePCMSink(handle: handle)
        var startError: Error?
        var objcErr: NSError?

        let ok = chime_objc_try({
            let input = engine.inputNode
            let hwFormat = input.inputFormat(forBus: 0)
            guard hwFormat.sampleRate.isFinite, hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
                startError = VoiceCaptureError.noInputDevice
                return
            }
            // Passing `format: nil` adopts the live hardware bus format and prevents CoreAudio
            // sample-rate / channel-count mismatch `NSException`s on Bluetooth & multi-channel mics.
            input.installTap(onBus: 0, bufferSize: 1024, format: nil, block: VoicePCMSink.makeTapBlock(sink))
            engine.prepare()
            do {
                try engine.start()
            } catch {
                input.removeTap(onBus: 0)
                startError = error
            }
        }, &objcErr)

        if !ok {
            let reason = objcErr?.localizedDescription ?? "音频输入初始化异常"
            _ = chime_objc_try({
                engine.stop()
                engine.inputNode.removeTap(onBus: 0)
            }, nil)
            throw VoiceCaptureError.objcException(reason)
        }
        if let startError {
            throw startError
        }
        self.engine = engine
        self.activeSink = sink
    }

    func stop() {
        activeSink?.invalidate()
        activeSink = nil
        guard let engine else { return }
        _ = chime_objc_try({
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
        }, nil)
        self.engine = nil
    }
}

/// Hold-to-talk 100% offline MLX voice dictation controller.
///
/// Architecture (`clade:DES-358`):
/// - Disabled by default (`voice.enabled == false`).
/// - Runs `Qwen3-ASR-0.6B` in an isolated `Chime --voice-worker` subprocess (warm for 120s, then
///   exits to return 100% of Metal unified memory).
/// - Streams live previews inline + HUD while holding the hotkey; commits once via plain
///   `insertText(..., replacementRange: NSNotFound)` on release (zero backward replacement, zero
///   `CGEventTap` / Accessibility requirement).
@MainActor
public final class ChimeVoiceController {
    public static let shared = ChimeVoiceController()
    nonisolated static let sampleRate: Double = 16_000

    private enum Phase {
        case idle
        case arming
        case recording
        case finishing
    }

    private static let fnHoldThreshold: Duration = .milliseconds(120)
    private static let modifierHoldThreshold: Duration = .milliseconds(160)
    private static let escKeyCode: UInt16 = 0x35

    private let handle: OpaquePointer?
    private let capture = VoiceAudioCapture()
    private let decoder = JSONDecoder()

    private var phase: Phase = .idle
    private var hotkeyDown = false
    /// Prevents re-arming during the same physical key hold after a chord, cancel, or completed utterance.
    private var holdDisarmed = false
    private var activeSpec: VoiceHotkeySpec?
    private var armTask: Task<Void, Never>?
    private var pollTask: Task<Void, Never>?
    private var target: (key: ObjectIdentifier, client: IMKTextInput)?
    private var hasMarkedText = false
    private var lastText = ""
    /// Rolling finalized segments already committed during the current long dictation session.
    private var sessionCommittedText = ""
    /// RAM-only copy of the most recent completed dictation transcript (never persisted to disk)
    /// so users can recover text in 1 click if a third-party app ever ignores `insertText`.
    public private(set) var lastCompletedTranscript = ""

    private init() {
        handle = chime_voice_new()
    }

    public static func hotkeyLabel(_ hotkey: String) -> String {
        VoiceHotkeySpec.spec(for: hotkey).label
    }

    public var isActive: Bool {
        phase != .idle
    }

    /// Terminates the warm `--voice-worker` subprocess immediately (e.g. when user disables voice
    /// or cleans up local model files).
    public func shutdownWorker() {
        cancelSession()
        if let handle {
            chime_voice_shutdown_worker(handle)
        }
    }

    // MARK: - Event intake

    public func handleFlagsChanged(keyCode: UInt16, flags: NSEvent.ModifierFlags) {
        let voice = ChimeEngineBridge.shared.currentConfig.voice
        guard voice.enabled else {
            cancelArming()
            hotkeyDown = false
            holdDisarmed = false
            return
        }
        let spec = VoiceHotkeySpec.spec(for: voice.hotkey)
        let hardwareRaw: UInt = if (flags.rawValue & VoiceHotkeySpec.allDeviceMasks) == 0 && flags.contains(spec.flag) {
            UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
        } else {
            0
        }
        let down = spec.isDown(
            keyCode: keyCode,
            flags: flags,
            hardwareRawFlags: hardwareRaw,
            previousDown: hotkeyDown
        )
        let otherHeld = spec.hasOtherChordModifiers(flags)

        if !down {
            holdDisarmed = false
        }

        switch phase {
        case .idle:
            if down && !otherHeld && !holdDisarmed {
                beginArming(spec)
            } else if down && otherHeld {
                holdDisarmed = true
            }
        case .arming:
            if !down {
                cancelArming()
            } else if otherHeld {
                holdDisarmed = true
                cancelArming()
            }
        case .recording:
            if !down {
                finishRecording()
            }
        case .finishing:
            break
        }
        hotkeyDown = down
    }

    /// Returns `true` when the keyDown event is consumed by active dictation.
    public func interceptKeyDown(keyCode: UInt16, flags: NSEvent.ModifierFlags) -> Bool {
        switch phase {
        case .idle:
            return false
        case .arming:
            holdDisarmed = true
            cancelArming()
            return false
        case .recording:
            if keyCode == Self.escKeyCode {
                holdDisarmed = true
                cancelSession()
            }
            return true
        case .finishing:
            if keyCode == Self.escKeyCode {
                holdDisarmed = true
                cancelSession()
                return true
            }
            guard !IsSecureEventInputEnabled(), ChimeEngineBridge.shared.currentConfig.voice.enabled else {
                cancelSession()
                return false
            }
            // Typing takes priority: commit the freshest recognized text immediately.
            let latest = handle.flatMap { snapshot($0) }
            if let chunks = latest?.commit_chunks, !chunks.isEmpty {
                commitRollingChunks(chunks)
            }
            let tail = (latest?.state == "done" && !(latest?.text.isEmpty ?? true)) ? latest?.text : lastText
            endSession(commit: tail, error: latest?.error, limitReached: latest?.limit_reached ?? false)
            return false
        }
    }

    public func noteMouseDown() {
        if phase == .arming {
            holdDisarmed = true
        }
        cancelArming()
    }

    public func controllerDeactivated(_ key: ObjectIdentifier) {
        cancelArming()
        if let target, target.key == key, phase != .idle {
            // Preserve recognized text on unexpected focus loss instead of silently dropping it.
            let latest = handle.flatMap { snapshot($0) }
            if let chunks = latest?.commit_chunks, !chunks.isEmpty {
                commitRollingChunks(chunks)
            }
            let rescue = !(latest?.text.isEmpty ?? true) ? latest?.text : (lastText.isEmpty ? nil : lastText)
            if let handle {
                chime_voice_cancel(handle)
            }
            endSession(commit: rescue, error: nil, limitReached: latest?.limit_reached ?? false)
        }
    }

    // MARK: - Session lifecycle

    private func beginArming(_ spec: VoiceHotkeySpec) {
        guard ChimeEngineBridge.isChimeSelectedInTIS() else {
            voiceLog.notice("arm skipped: Chime not selected in TIS")
            return
        }
        let check = ChimeEngineBridge.shared.editableVoiceClient()
        guard check.target != nil else {
            voiceLog.notice("arm skipped: non-editable target (\(check.blockReason ?? "unknown", privacy: .public))")
            return
        }
        guard !IsSecureEventInputEnabled() else {
            voiceLog.notice("arm blocked: secure event input active")
            return
        }
        phase = .arming
        voiceLog.notice("arming hold-to-talk for \(spec.label, privacy: .public)")

        // Pre-roll microphone capture at t=0 ms (when already authorized & model installed) so
        // CoreAudio spin-up overlaps with the hold threshold and the first spoken syllable is
        // never clipped.
        if AVCaptureDevice.authorizationStatus(for: .audio) == .authorized {
            VoiceModelManager.shared.refresh()
            if VoiceModelManager.shared.installed {
                try? capture.startPreRoll()
            }
        }

        let threshold = spec.flag == .function ? Self.fnHoldThreshold : Self.modifierHoldThreshold
        armTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: threshold)
            guard let self, !Task.isCancelled, self.phase == .arming else { return }
            self.armTask = nil
            let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
            let held = NSEvent.ModifierFlags(rawValue: cgRaw)
            let stillDown = spec.isDown(
                keyCode: 0,
                flags: held,
                hardwareRawFlags: cgRaw,
                previousDown: true
            )
            let clean = !spec.hasOtherChordModifiers(held)
            guard stillDown, clean, NSEvent.pressedMouseButtons == 0 else {
                voiceLog.notice("arm aborted at threshold: cgRaw=\(cgRaw, privacy: .public) stillDown=\(stillDown, privacy: .public) clean=\(clean, privacy: .public)")
                self.capture.stop()
                self.phase = .idle
                if !stillDown {
                    self.hotkeyDown = false
                    self.holdDisarmed = false
                }
                return
            }
            self.startRecording(spec)
        }
    }

    private func cancelArming() {
        armTask?.cancel()
        armTask = nil
        if phase == .arming {
            capture.stop()
            phase = .idle
        }
    }

    private func startRecording(_ spec: VoiceHotkeySpec) {
        let check = ChimeEngineBridge.shared.editableVoiceClient()
        guard !IsSecureEventInputEnabled(),
              ChimeEngineBridge.shared.currentConfig.voice.enabled,
              let handle,
              let active = check.target
        else {
            voiceLog.notice("startRecording skipped: \(check.blockReason ?? "guard_failed", privacy: .public)")
            capture.stop()
            phase = .idle
            return
        }
        holdDisarmed = true

        let caret = active.caret
        VoiceModelManager.shared.refresh()
        guard VoiceModelManager.shared.installed else {
            capture.stop()
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "请先在「偏好设置 → 语音输入」下载离线语音模型",
                anchor: caret,
                isError: true
            )
            return
        }

        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            break
        case .notDetermined:
            capture.stop()
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "首次语音输入需要麦克风权限，授权后再次按住 \(spec.label) 说话",
                anchor: caret,
                isError: false
            )
            Task { _ = await AVCaptureDevice.requestAccess(for: .audio) }
            return
        default:
            capture.stop()
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "麦克风权限已关闭：请在「系统设置 › 隐私与安全性 › 麦克风」中允许 Chime",
                anchor: caret,
                isError: true
            )
            return
        }

        guard let exePath = Bundle.main.executableURL?.path else {
            capture.stop()
            phase = .idle
            return
        }
        let config = ChimeEngineBridge.shared.currentConfig.voice
        let modelDir = VoiceModelManager.shared.pack.packDirectory.path
        let biasPrompt = config.context_biasing
            ? ChimeEngineBridge.shared.voiceBiasPrompt(controllerKey: active.key)
            : ""

        let errPtr: UnsafeMutablePointer<CChar>? = exePath.withCString { exeC in
            modelDir.withCString { dirC in
                biasPrompt.withCString { promptC in
                    config.output_style.withCString { styleC in
                        chime_voice_start(
                            handle,
                            exeC,
                            dirC,
                            promptC,
                            config.live_preview,
                            config.max_record_secs,
                            styleC
                        )
                    }
                }
            }
        }
        if let errPtr {
            let msg = String(cString: errPtr)
            chime_string_free(errPtr)
            voiceLog.error("chime_voice_start failed: \(msg, privacy: .public)")
            capture.stop()
            phase = .idle
            VoiceInputPanel.shared.flash(message: "语音启动失败：\(msg)", anchor: caret, isError: true)
            return
        }

        ChimeEngineBridge.shared.discardCompositionForVoice(controllerKey: active.key)
        CandidatePanel.shared.hide()
        StatusToastPanel.shared.hide()

        do {
            try capture.promoteOrStart(handle: handle)
        } catch {
            chime_voice_cancel(handle)
            voiceLog.error("AVAudioEngine start failed: \(error.localizedDescription, privacy: .public)")
            capture.stop()
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "无法打开麦克风：\(error.localizedDescription)",
                anchor: caret,
                isError: true
            )
            return
        }

        target = (active.key, active.client)
        activeSpec = spec
        hasMarkedText = false
        lastText = ""
        sessionCommittedText = ""
        phase = .recording
        voiceLog.info("voice dictation recording started")
        VoiceInputPanel.shared.present(anchor: caret, hotkeyLabel: spec.label)
        startPolling()
    }

    private func finishRecording() {
        guard phase == .recording else { return }
        capture.stop()
        if let handle {
            chime_voice_stop(handle)
        }
        phase = .finishing
    }

    private func cancelSession() {
        cancelArming()
        capture.stop()
        if let handle {
            chime_voice_cancel(handle)
        }
        endSession(commit: nil, error: nil, limitReached: false)
    }

    /// Splits oversized transcripts into `<= 120`-character chunks (preferring punctuation bounds)
    /// so no macOS IMK / Electron / Chromium / WebView client ever drops an oversized XPC `insertText`.
    public nonisolated static func chunkTextForIMK(_ text: String, maxChars: Int = 120) -> [String] {
        guard text.count > maxChars else {
            return text.isEmpty ? [] : [text]
        }
        let chars = Array(text)
        var chunks: [String] = []
        var start = 0
        let breaks: Set<Character> = ["。", "！", "？", "；", "，", ".", "!", "?", ";", ",", "\n", " "]
        while start < chars.count {
            let hardEnd = min(start + maxChars, chars.count)
            if hardEnd == chars.count {
                chunks.append(String(chars[start..<hardEnd]))
                break
            }
            var split = hardEnd
            let minSearch = start + maxChars / 2
            var idx = hardEnd - 1
            while idx >= minSearch {
                if breaks.contains(chars[idx]) {
                    split = idx + 1
                    break
                }
                idx -= 1
            }
            chunks.append(String(chars[start..<split]))
            start = split
        }
        return chunks
    }

    private func joinSegment(_ existing: String, _ segment: String) -> String {
        guard !segment.isEmpty else { return existing }
        guard !existing.isEmpty else { return segment }
        let needsSpace = existing.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
            && segment.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
        return needsSpace ? "\(existing) \(segment)" : "\(existing)\(segment)"
    }

    private func insertTextSafely(_ text: String, into client: IMKTextInput) {
        let pieces = Self.chunkTextForIMK(text)
        for piece in pieces where !piece.isEmpty {
            client.insertText(piece, replacementRange: NSRange(location: NSNotFound, length: 0))
            hasMarkedText = false
        }
    }

    private func commitRollingChunks(_ chunks: [String]) {
        guard let target else { return }
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        for rawChunk in chunks where !rawChunk.isEmpty {
            let polished: String = if voiceCfg.output_style != "raw" {
                ChimeEngineBridge.shared.polishVoiceTranscript(controllerKey: target.key, transcript: rawChunk)
            } else {
                rawChunk
            }
            guard !polished.isEmpty else { continue }
            let needsLeadingSpace = !sessionCommittedText.isEmpty
                && sessionCommittedText.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                && polished.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
            let toInsert = needsLeadingSpace ? " \(polished)" : polished
            insertTextSafely(toInsert, into: target.client)
            sessionCommittedText = joinSegment(sessionCommittedText, polished)
            lastCompletedTranscript = sessionCommittedText
        }
        lastText = ""
    }

    private func endSession(commit text: String?, error: String?, limitReached: Bool) {
        pollTask?.cancel()
        pollTask = nil
        capture.stop()
        if let handle {
            chime_voice_end(handle)
        }
        let targetKey = target?.key
        let client = target?.client
        let priorCommitted = sessionCommittedText
        target = nil
        activeSpec = nil
        phase = .idle

        let rawCommitted = text ?? ""
        let voiceCfg = ChimeEngineBridge.shared.currentConfig.voice
        let committed: String = if !rawCommitted.isEmpty && voiceCfg.output_style != "raw" {
            ChimeEngineBridge.shared.polishVoiceTranscript(controllerKey: targetKey, transcript: rawCommitted)
        } else {
            rawCommitted
        }
        let fullTranscript = joinSegment(priorCommitted, committed)
        if !fullTranscript.isEmpty {
            lastCompletedTranscript = fullTranscript
        }

        if let client {
            if !committed.isEmpty {
                let needsLeadingSpace = !priorCommitted.isEmpty
                    && priorCommitted.last.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                    && committed.first.map { $0.isASCII && ($0.isLetter || $0.isNumber) } == true
                let toInsert = needsLeadingSpace ? " \(committed)" : committed
                insertTextSafely(toInsert, into: client)
            } else if hasMarkedText {
                client.setMarkedText(
                    "",
                    selectionRange: NSRange(location: 0, length: 0),
                    replacementRange: NSRange(location: NSNotFound, length: 0)
                )
            }
        }
        hasMarkedText = false
        lastText = ""
        sessionCommittedText = ""

        if let error {
            let suffix = fullTranscript.isEmpty ? "" : "（已识别内容已自动保留）"
            VoiceInputPanel.shared.flash(message: "语音识别出错：\(error)\(suffix)", anchor: nil, isError: true)
        } else if limitReached {
            VoiceInputPanel.shared.flash(
                message: fullTranscript.isEmpty ? "已达单次录音上限" : "已达单次录音上限，全部内容已自动上屏",
                anchor: nil,
                isError: false
            )
        } else if text != nil && fullTranscript.isEmpty {
            VoiceInputPanel.shared.flash(message: "未检测到清晰语音", anchor: nil, isError: false)
        } else {
            VoiceInputPanel.shared.dismiss()
        }
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(33))
                guard let self, !Task.isCancelled else { return }
                if !self.tick() {
                    return
                }
            }
        }
    }

    private func tick() -> Bool {
        guard !IsSecureEventInputEnabled(), ChimeEngineBridge.shared.currentConfig.voice.enabled else {
            cancelSession()
            return false
        }
        guard let handle, let snap = snapshot(handle) else {
            endSession(commit: lastText.isEmpty ? nil : lastText, error: nil, limitReached: false)
            return false
        }
        // Immediately commit any finalized rolling 12–16 s segments so long dictations never
        // accumulate fragile giant `markedText` buffers and can never lose completed paragraphs.
        if let chunks = snap.commit_chunks, !chunks.isEmpty {
            commitRollingChunks(chunks)
        }
        // Safety net if key-up event was missed by client app.
        if phase == .recording, let spec = activeSpec {
            let cgRaw = UInt(CGEventSource.flagsState(.combinedSessionState).rawValue)
            let held = NSEvent.ModifierFlags(rawValue: cgRaw)
            if !spec.isDown(keyCode: 0, flags: held, hardwareRawFlags: cgRaw, previousDown: true) {
                hotkeyDown = false
                holdDisarmed = false
                finishRecording()
            }
        }
        if phase == .recording && snap.state == "finishing" {
            capture.stop()
            phase = .finishing
        }

        switch snap.state {
        case "done":
            let finalTail = snap.text.isEmpty ? lastText : snap.text
            endSession(commit: finalTail, error: snap.error, limitReached: snap.limit_reached)
            return false
        case "cancelled":
            endSession(commit: nil, error: nil, limitReached: false)
            return false
        default:
            break
        }

        if snap.text != lastText {
            lastText = snap.text
            showInlinePreview(snap.text)
        }

        let hudText = joinSegment(sessionCommittedText, snap.text)
        VoiceInputPanel.shared.update(
            text: hudText,
            level: snap.level,
            elapsedMs: snap.elapsed_ms,
            hotkeyLabel: activeSpec?.label ?? "右 ⌥",
            errorMessage: snap.error.map { "⚠︎ \($0)" },
            listening: phase == .recording
        )
        return true
    }

    private func showInlinePreview(_ text: String) {
        guard ChimeEngineBridge.shared.currentConfig.voice.live_preview,
              let client = target?.client
        else {
            return
        }
        client.setMarkedText(
            text,
            selectionRange: NSRange(location: text.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0)
        )
        hasMarkedText = !text.isEmpty
    }

    private func snapshot(_ handle: OpaquePointer) -> VoiceSnapshotDTO? {
        guard let ptr = chime_voice_snapshot(handle) else { return nil }
        defer { chime_string_free(ptr) }
        return try? decoder.decode(VoiceSnapshotDTO.self, from: Data(String(cString: ptr).utf8))
    }
}
