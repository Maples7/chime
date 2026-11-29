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
}

/// Feeds one audio tap buffer into `AVAudioConverter` once without terminating resampler state.
private final class OneShotAudioFeeder: @unchecked Sendable {
    private var buffer: AVAudioPCMBuffer?

    init(_ buffer: AVAudioPCMBuffer) {
        self.buffer = buffer
    }

    func next(_ outStatus: UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? {
        guard let buffer else {
            outStatus.pointee = .noDataNow
            return nil
        }
        self.buffer = nil
        outStatus.pointee = .haveData
        return buffer
    }
}

/// Resamples realtime microphone buffers to `16 kHz` mono `f32` and pushes them to Rust without blocking.
private final class VoicePCMSink: @unchecked Sendable {
    private let converter: AVAudioConverter
    private let outFormat: AVAudioFormat
    private let ratio: Double
    private let handle: OpaquePointer

    init?(inputFormat: AVAudioFormat, handle: OpaquePointer) {
        guard let out = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: ChimeVoiceController.sampleRate,
            channels: 1,
            interleaved: false
        ),
            let conv = AVAudioConverter(from: inputFormat, to: out)
        else {
            return nil
        }
        self.converter = conv
        self.outFormat = out
        self.ratio = out.sampleRate / inputFormat.sampleRate
        self.handle = handle
    }

    func consume(_ buffer: AVAudioPCMBuffer) {
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return }
        let feeder = OneShotAudioFeeder(buffer)
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, outStatus in
            feeder.next(outStatus)
        }
        guard status != .error, out.frameLength > 0, let channel = out.floatChannelData?[0] else { return }
        chime_voice_push_pcm(handle, channel, Int(out.frameLength))
    }

    nonisolated static func makeTapBlock(_ sink: VoicePCMSink) -> AVAudioNodeTapBlock {
        { buffer, _ in sink.consume(buffer) }
    }
}

private enum VoiceCaptureError: LocalizedError {
    case noInputDevice
    case unsupportedFormat

    var errorDescription: String? {
        switch self {
        case .noInputDevice: "没有可用的麦克风输入设备"
        case .unsupportedFormat: "麦克风音频格式无法转换为 16 kHz 单声道"
        }
    }
}

/// Owns a fresh `AVAudioEngine` per recording so AirPods / USB mic switches are picked up cleanly.
@MainActor
private final class VoiceAudioCapture {
    private var engine: AVAudioEngine?

    func start(handle: OpaquePointer) throws {
        stop()
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw VoiceCaptureError.noInputDevice
        }
        guard let sink = VoicePCMSink(inputFormat: format, handle: handle) else {
            throw VoiceCaptureError.unsupportedFormat
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: format, block: VoicePCMSink.makeTapBlock(sink))
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw error
        }
        self.engine = engine
    }

    func stop() {
        guard let engine else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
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

    private static let holdThreshold: Duration = .milliseconds(280)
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
            endSession(commit: latest?.state == "done" ? latest?.text : lastText, error: latest?.error)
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
            cancelSession()
        }
    }

    // MARK: - Session lifecycle

    private func beginArming(_ spec: VoiceHotkeySpec) {
        guard ChimeEngineBridge.isChimeSelectedInTIS() else {
            voiceLog.notice("arm skipped: Chime not selected in TIS")
            return
        }
        guard ChimeEngineBridge.shared.activeTextClient() != nil else {
            voiceLog.notice("arm deferred: no active IMKTextInput client yet")
            return
        }
        guard !IsSecureEventInputEnabled() else {
            voiceLog.notice("arm blocked: secure event input active")
            return
        }
        phase = .arming
        voiceLog.notice("arming hold-to-talk for \(spec.label, privacy: .public)")
        armTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: Self.holdThreshold)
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
            phase = .idle
        }
    }

    private func startRecording(_ spec: VoiceHotkeySpec) {
        guard !IsSecureEventInputEnabled(),
              ChimeEngineBridge.shared.currentConfig.voice.enabled,
              let handle,
              let active = ChimeEngineBridge.shared.activeTextClient()
        else {
            voiceLog.debug("startRecording skipped: guard failed")
            phase = .idle
            return
        }
        holdDisarmed = true

        let caret = ChimeEngineBridge.shared.caretRect(for: active.key)
        VoiceModelManager.shared.refresh()
        guard VoiceModelManager.shared.installed else {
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
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "首次语音输入需要麦克风权限，授权后再次按住 \(spec.label) 说话",
                anchor: caret,
                isError: false
            )
            AVCaptureDevice.requestAccess(for: .audio) { _ in }
            return
        default:
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "麦克风权限已关闭：请在「系统设置 › 隐私与安全性 › 麦克风」中允许 Chime",
                anchor: caret,
                isError: true
            )
            return
        }

        guard let exePath = Bundle.main.executableURL?.path else {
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
                    chime_voice_start(
                        handle,
                        exeC,
                        dirC,
                        promptC,
                        config.live_preview,
                        config.max_record_secs
                    )
                }
            }
        }
        if let errPtr {
            let msg = String(cString: errPtr)
            chime_string_free(errPtr)
            voiceLog.error("chime_voice_start failed: \(msg, privacy: .public)")
            phase = .idle
            VoiceInputPanel.shared.flash(message: "语音启动失败：\(msg)", anchor: caret, isError: true)
            return
        }

        ChimeEngineBridge.shared.discardCompositionForVoice(controllerKey: active.key)
        CandidatePanel.shared.hide()
        StatusToastPanel.shared.hide()

        do {
            try capture.start(handle: handle)
        } catch {
            chime_voice_cancel(handle)
            voiceLog.error("AVAudioEngine start failed: \(error.localizedDescription, privacy: .public)")
            phase = .idle
            VoiceInputPanel.shared.flash(
                message: "无法打开麦克风：\(error.localizedDescription)",
                anchor: caret,
                isError: true
            )
            return
        }

        target = active
        activeSpec = spec
        hasMarkedText = false
        lastText = ""
        phase = .recording
        voiceLog.info("voice dictation recording started")
        VoiceInputPanel.shared.present(anchor: caret, hint: recordingHint(spec: spec, elapsedMs: 0))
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
        endSession(commit: nil, error: nil)
    }

    private func endSession(commit text: String?, error: String?) {
        pollTask?.cancel()
        pollTask = nil
        capture.stop()
        if let handle {
            chime_voice_end(handle)
        }
        let client = target?.client
        target = nil
        activeSpec = nil
        phase = .idle

        let committed = text ?? ""
        if let client {
            if !committed.isEmpty {
                client.insertText(committed, replacementRange: NSRange(location: NSNotFound, length: 0))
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

        if let error {
            VoiceInputPanel.shared.flash(message: "语音识别出错：\(error)", anchor: nil, isError: true)
        } else if text != nil && committed.isEmpty {
            VoiceInputPanel.shared.flash(message: "未检测到清晰语音", anchor: nil, isError: false)
        } else {
            VoiceInputPanel.shared.dismiss()
        }
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(60))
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
            endSession(commit: nil, error: nil)
            return false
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
            endSession(commit: snap.text, error: snap.error)
            return false
        case "cancelled":
            endSession(commit: nil, error: nil)
            return false
        default:
            break
        }

        if snap.text != lastText {
            lastText = snap.text
            showInlinePreview(snap.text)
        }

        let hint: String = if let error = snap.error {
            "⚠︎ \(error)"
        } else if phase == .recording, let spec = activeSpec {
            recordingHint(spec: spec, elapsedMs: snap.elapsed_ms)
        } else {
            "生成最终稿中… · Esc 取消"
        }
        VoiceInputPanel.shared.update(
            text: snap.text,
            level: snap.level,
            hint: hint,
            isError: snap.error != nil,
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

    private func recordingHint(spec: VoiceHotkeySpec, elapsedMs: UInt64) -> String {
        let secs = Int(elapsedMs / 1000)
        let timer = String(format: "%d:%02d", secs / 60, secs % 60)
        return "离线聆听中 \(timer) · 松开 \(spec.label) 上屏 · Esc 取消"
    }

    private func snapshot(_ handle: OpaquePointer) -> VoiceSnapshotDTO? {
        guard let ptr = chime_voice_snapshot(handle) else { return nil }
        defer { chime_string_free(ptr) }
        return try? decoder.decode(VoiceSnapshotDTO.self, from: Data(String(cString: ptr).utf8))
    }
}
