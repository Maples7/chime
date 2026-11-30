import SwiftUI

/// Foreground offline voice dictation sheet launched via `chime://dictate` (`DES-359 §5.1 Mode A`).
///
/// Captures 16 kHz mono PCM via `AVAudioEngine`, feeds `ChimeVoiceBackend`, and writes finalized
/// text atomically into `group.app.tyrchen.chime/voice-handoff.json` + posts Darwin Notification
/// so `ChimeKeyboard.appex` inserts it automatically when switching back to the host app.
struct DictationSheetView: View {
    @Environment(\.dismiss) private var dismiss

    let modelStore: VoiceModelStore
    let settings: ChimeSharedSettings
    let onCommittedLocally: ((String) -> Void)?

    @State private var audioManager = AudioCaptureManager()
    @State private var backend: any ChimeVoiceBackend = ChimeVoiceBackendFactory.makeDefault()
    @State private var transcript: String = ""
    @State private var statusBanner: String = "点击下方麦克风开始 100% 离线语音听写"
    @State private var isDecoding: Bool = false
    @State private var handoffSaved: Bool = false
    @State private var metricsLabel: String = ""

    var body: some View {
        NavigationStack {
            VStack(spacing: 18) {
                backendHeaderCard

                waveformView
                    .frame(height: 68)
                    .padding(.horizontal)

                Text(statusBanner)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)

                if !metricsLabel.isEmpty {
                    Text(metricsLabel)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("识别结果（可微调后回填）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    TextEditor(text: $transcript)
                        .frame(minHeight: 110, maxHeight: 160)
                        .padding(8)
                        .background(Color(.secondarySystemBackground))
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                }
                .padding(.horizontal)

                Spacer()

                actionControls
                    .padding(.horizontal)
                    .padding(.bottom, 12)
            }
            .padding(.top, 12)
            .navigationTitle("Chime 离线语音")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") {
                        audioManager.stopRecording()
                        dismiss()
                    }
                }
            }
            .onDisappear {
                audioManager.stopRecording()
            }
        }
    }

    private var backendHeaderCard: some View {
        HStack(spacing: 10) {
            Image(systemName: backend.isNativeInferenceAvailable ? "cpu.fill" : "waveform.badge.magnifyingglass")
                .font(.title3)
                .foregroundStyle(backend.isNativeInferenceAvailable ? .green : .orange)
            VStack(alignment: .leading, spacing: 2) {
                Text(backend.backendName)
                    .font(.subheadline.weight(.semibold))
                Text(backend.diagnosticStatus)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
        }
        .padding(12)
        .background(Color(.secondarySystemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .padding(.horizontal)
    }

    private var waveformView: some View {
        GeometryReader { geo in
            let bars = audioManager.waveformSamples
            let barWidth = max(3, (geo.size.width - CGFloat(bars.count - 1) * 3) / CGFloat(bars.count))
            HStack(alignment: .center, spacing: 3) {
                ForEach(Array(bars.enumerated()), id: \.offset) { _, value in
                    Capsule()
                        .fill(audioManager.isRecording ? Color.accentColor : Color.secondary.opacity(0.35))
                        .frame(
                            width: barWidth,
                            height: max(6, CGFloat(value) * geo.size.height)
                        )
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        }
        .padding(.vertical, 8)
        .padding(.horizontal, 12)
        .background(Color(.secondarySystemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 14))
    }

    private var actionControls: some View {
        VStack(spacing: 12) {
            if handoffSaved {
                Label("已写入 App Group 共享区 — 切回原 App 即可自动上屏", systemImage: "checkmark.circle.fill")
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(.green)
            }

            HStack(spacing: 14) {
                Button {
                    Task { await toggleRecording() }
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: audioManager.isRecording ? "stop.fill" : "mic.fill")
                        Text(audioManager.isRecording
                             ? String(format: "停止录音 (%.1fs)", audioManager.elapsedSeconds)
                             : (isDecoding ? "正在离线识别…" : "开始说话"))
                    }
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 14)
                }
                .buttonStyle(.borderedProminent)
                .tint(audioManager.isRecording ? .red : .accentColor)
                .disabled(isDecoding)

                Button {
                    commitAndReturn()
                } label: {
                    Label("插入并返回", systemImage: "arrow.uturn.backward.circle.fill")
                        .font(.headline)
                        .padding(.vertical, 14)
                        .padding(.horizontal, 14)
                }
                .buttonStyle(.bordered)
                .disabled(transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isDecoding)
            }
        }
    }

    private func toggleRecording() async {
        if audioManager.isRecording {
            audioManager.stopRecording()
            await finalizeTranscription()
            return
        }

        handoffSaved = false
        metricsLabel = ""

        if backend.isNativeInferenceAvailable {
            guard let packDir = ChimeAppGroup.activeVoicePackDirectory(), modelStore.isModelReady else {
                statusBanner = "请先在「离线语音」标签页下载并校验语音模型（默认 0 字节）。"
                return
            }
            do {
                statusBanner = "正在加载本地 Qwen3-ASR 权重…"
                try await backend.loadModel(at: packDir)
            } catch {
                statusBanner = error.localizedDescription
                return
            }
        }

        await backend.resetAudio()
        let activeBackend = backend
        let started = await audioManager.startRecording { chunk in
            Task {
                await activeBackend.pushPCM(chunk)
            }
        }
        if started {
            statusBanner = "正在本地录音（16 kHz 单声道，音频绝不上传）…"
        } else if let err = audioManager.errorMessage {
            statusBanner = err
        }
    }

    private func finalizeTranscription() async {
        isDecoding = true
        statusBanner = "正在设备端完成离线识别…"
        let res = await backend.flush(systemPrompt: "", outputStyle: settings.voiceOutputStyle)
        isDecoding = false

        if res.audioMs > 0 {
            metricsLabel = "音频 \(res.audioMs) ms · 推理 \(res.elapsedMs) ms"
        }
        if let err = res.error, !err.isEmpty {
            statusBanner = err
        } else if res.text.isEmpty {
            statusBanner = "未检测到有效语音，请重试。"
        } else {
            transcript = res.text
            statusBanner = "识别完成，点击「插入并返回」即可自动回填至原应用。"
        }
    }

    private func commitAndReturn() {
        let trimmed = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let wrote = VoiceHandoffStore.write(finalText: trimmed)
        onCommittedLocally?(trimmed)
        if wrote {
            handoffSaved = true
            statusBanner = "已通过 App Group 同步至键盘扩展，点击左上角返回原 App 即可自动上屏。"
        } else {
            statusBanner = "当前环境未配置 App Group 容器，文本已保留在应用内。"
        }
    }
}
