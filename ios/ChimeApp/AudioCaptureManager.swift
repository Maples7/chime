@preconcurrency import AVFoundation
import Foundation
import Observation

/// Foreground `AVAudioEngine` 16 kHz mono float32 PCM recorder with live amplitude waveform
/// metering for `Chime.app` (`DES-359 §5.1` — runs strictly in host app, never in `.appex`).
@MainActor
@Observable
final class AudioCaptureManager {
    private(set) var isRecording: Bool = false
    private(set) var elapsedSeconds: TimeInterval = 0
    private(set) var currentLevel: Float = 0
    private(set) var waveformSamples: [Float] = Array(repeating: 0.05, count: 36)
    private(set) var permissionDenied: Bool = false
    private(set) var errorMessage: String?

    private let engine = AVAudioEngine()
    private var startDate: Date?
    private var elapsedTimer: Timer?
    private var onPCMChunk: (@Sendable ([Float]) -> Void)?

    func requestPermissionIfNeeded() async -> Bool {
        let granted = await AVAudioApplication.requestRecordPermission()
        permissionDenied = !granted
        if !granted {
            errorMessage = "未获得麦克风权限，请在 iOS「设置 → Chime」中开启麦克风。"
        }
        return granted
    }

    func startRecording(onPCM: @escaping @Sendable ([Float]) -> Void) async -> Bool {
        errorMessage = nil
        guard await requestPermissionIfNeeded() else { return false }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: [.duckOthers])
            try session.setPreferredSampleRate(16_000)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let inputNode = engine.inputNode
            let hwFormat = inputNode.outputFormat(forBus: 0)
            guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
                errorMessage = "当前设备无可用麦克风输入通道。"
                return false
            }

            guard let targetFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: 16_000,
                channels: 1,
                interleaved: false
            ) else {
                errorMessage = "无法创建 16 kHz 单声道音频格式。"
                return false
            }

            let converter = AVAudioConverter(from: hwFormat, to: targetFormat)
            self.onPCMChunk = onPCM

            inputNode.removeTap(onBus: 0)
            // Must install the audio tap from a `nonisolated` helper so Swift 6 does NOT emit a
            // `@MainActor` runtime isolation check inside CoreAudio's `RealtimeMessenger` callback.
            Self.installNonisolatedTap(
                on: inputNode,
                hwFormat: hwFormat,
                converter: converter,
                targetFormat: targetFormat,
                onPCM: onPCM
            ) { [weak self] level in
                Task { @MainActor [weak self] in
                    self?.recordLevelSample(level)
                }
            }

            engine.prepare()
            try engine.start()

            isRecording = true
            startDate = Date()
            elapsedSeconds = 0
            waveformSamples = Array(repeating: 0.05, count: 36)
            startElapsedTimer()
            return true
        } catch {
            errorMessage = "启动录音失败：\(error.localizedDescription)"
            stopRecording()
            return false
        }
    }

    func stopRecording() {
        elapsedTimer?.invalidate()
        elapsedTimer = nil
        if engine.isRunning {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        isRecording = false
        currentLevel = 0
        onPCMChunk = nil
    }

    private func startElapsedTimer() {
        elapsedTimer?.invalidate()
        elapsedTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let start = self.startDate else { return }
                self.elapsedSeconds = Date().timeIntervalSince(start)
            }
        }
    }

    private func recordLevelSample(_ level: Float) {
        currentLevel = level
        if waveformSamples.count >= 36 {
            waveformSamples.removeFirst()
        }
        waveformSamples.append(max(0.05, min(1.0, level)))
    }

    private nonisolated static func installNonisolatedTap(
        on inputNode: AVAudioInputNode,
        hwFormat: AVAudioFormat,
        converter: AVAudioConverter?,
        targetFormat: AVAudioFormat,
        onPCM: @escaping @Sendable ([Float]) -> Void,
        onLevel: @escaping @Sendable (Float) -> Void
    ) {
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { buffer, _ in
            let samples = Self.convertTo16kMono(buffer: buffer, converter: converter, targetFormat: targetFormat)
            guard !samples.isEmpty else { return }
            let level = Self.computeRMSLevel(samples)
            onPCM(samples)
            onLevel(level)
        }
    }

    private nonisolated static func convertTo16kMono(
        buffer: AVAudioPCMBuffer,
        converter: AVAudioConverter?,
        targetFormat: AVAudioFormat
    ) -> [Float] {
        if buffer.format.sampleRate == 16_000,
           buffer.format.channelCount == 1,
           let ptr = buffer.floatChannelData?[0]
        {
            return Array(UnsafeBufferPointer(start: ptr, count: Int(buffer.frameLength)))
        }

        guard let converter else { return [] }
        let ratio = targetFormat.sampleRate / buffer.format.sampleRate
        let outFrames = AVAudioFrameCount(max(1, Int(Double(buffer.frameLength) * ratio) + 16))
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outFrames) else {
            return []
        }

        final class InputFlag: @unchecked Sendable {
            var consumed = false
        }
        let flag = InputFlag()
        var convError: NSError?
        converter.convert(to: outBuffer, error: &convError) { _, outStatus in
            if flag.consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            flag.consumed = true
            outStatus.pointee = .haveData
            return buffer
        }

        guard convError == nil,
              outBuffer.frameLength > 0,
              let ptr = outBuffer.floatChannelData?[0]
        else {
            return []
        }
        return Array(UnsafeBufferPointer(start: ptr, count: Int(outBuffer.frameLength)))
    }

    private nonisolated static func computeRMSLevel(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSq: Float = 0
        for s in samples {
            sumSq += s * s
        }
        let rms = sqrt(sumSq / Float(samples.count))
        return min(1.0, rms * 6.5)
    }
}
