import SwiftUI
import UIKit

/// Step-by-step onboarding, keyboard enablement status, privacy tier breakdown, and embedded
/// live Test Scratchpad (`DES-359 §6.1`).
struct SetupView: View {
    @Binding var scratchpadText: String
    let settings: ChimeSharedSettings
    let onOpenDictation: () -> Void

    @State private var isKeyboardEnabled: Bool = false

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack(spacing: 14) {
                        Image(systemName: "keyboard.fill")
                            .font(.system(size: 32))
                            .foregroundStyle(Color.accentColor)
                            .frame(width: 52, height: 52)
                            .background(Color.accentColor.opacity(0.12))
                            .clipShape(RoundedRectangle(cornerRadius: 12))

                        VStack(alignment: .leading, spacing: 4) {
                            Text("Chime 离线拼音输入法")
                                .font(.headline)
                            Text("共享 Rust 核心 · 纯 UIKit 低内存键盘 · 100% 离线")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 4)

                    HStack {
                        Label(
                            isKeyboardEnabled ? "已在系统中启用 Chime 键盘" : "尚未在系统设置中启用 Chime 键盘",
                            systemImage: isKeyboardEnabled ? "checkmark.circle.fill" : "exclamationmark.circle.fill"
                        )
                        .foregroundStyle(isKeyboardEnabled ? .green : .orange)
                        Spacer()
                    }
                }

                Section("三步开启 Chime 键盘") {
                    SetupStepRow(number: "1", title: "打开 iOS「设置 → 通用 → 键盘 → 键盘」")
                    SetupStepRow(number: "2", title: "点击「添加新键盘…」并选择「Chime」")
                    SetupStepRow(number: "3", title: "可选：进入「Chime 拼音」开启「允许完全访问」以启用 App Group 跨进程离线语音与设置实时同步")

                    Button {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    } label: {
                        Label("前往 iOS 系统设置", systemImage: "gear")
                            .font(.body.weight(.semibold))
                    }
                }

                Section("两级最小隐私权限") {
                    VStack(alignment: .leading, spacing: 6) {
                        Label("纯离线隐私模式（无需「允许完全访问」）", systemImage: "lock.shield.fill")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.green)
                        Text("完整支持 26 键全拼/双拼、2D 触控纠错、模糊音、中英混输、智能标点与 Emoji，系统级零网络隔离。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 2)

                    VStack(alignment: .leading, spacing: 6) {
                        Label("离线增强模式（可选开启「允许完全访问」）", systemImage: "waveform.circle.fill")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.blue)
                        Text("额外解锁 App Group 个人词库共享、设置热同步与 100% 离线语音回填（绝不上传任何打字或音频数据）。")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 2)
                }

                Section {
                    TextEditor(text: $scratchpadText)
                        .frame(minHeight: 120)
                        .font(.body)

                    HStack {
                        Button("清空测试区", role: .destructive) {
                            scratchpadText = ""
                        }
                        Spacer()
                        Button {
                            onOpenDictation()
                        } label: {
                            Label("测试离线语音", systemImage: "mic.fill")
                        }
                    }
                } header: {
                    Text("实时打字与语音测试区（切到 Chime 键盘立刻体验）")
                } footer: {
                    Text("提示：长按空格键可左右滑动移动光标；长按退格键可连续按词回删；点击候选栏右侧箭头可展开多行候选。")
                }
            }
            .navigationTitle("Chime")
            .onAppear {
                refreshKeyboardEnabledStatus()
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in
                refreshKeyboardEnabledStatus()
            }
        }
    }

    private func refreshKeyboardEnabledStatus() {
        let modes = UITextInputMode.activeInputModes
        isKeyboardEnabled = modes.contains { mode in
            let id = (mode.value(forKey: "identifier") as? String) ?? ""
            return id.contains("app.tyrchen.chime")
        }
    }
}

private struct SetupStepRow: View {
    let number: String
    let title: String

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Text(number)
                .font(.caption.weight(.bold))
                .foregroundStyle(.white)
                .frame(width: 22, height: 22)
                .background(Color.accentColor)
                .clipShape(Circle())
            Text(title)
                .font(.subheadline)
        }
        .padding(.vertical, 2)
    }
}
