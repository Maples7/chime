import SwiftUI

/// Keyboard preferences synchronized to `group.app.tyrchen.chime` (`DES-359 §3.1`).
struct SettingsView: View {
    @Binding var settings: ChimeSharedSettings
    @State private var engineStatus: ChimeEngineStatus?
    @State private var showClearHabitsConfirm: Bool = false
    @State private var clearedNotice: Bool = false

    var body: some View {
        NavigationStack {
            Form {
                Section("输入方案") {
                    Picker("拼音 / 双拼方案", selection: $settings.scheme) {
                        ForEach(ChimePinyinScheme.allCases) { scheme in
                            Text(scheme.displayName).tag(scheme)
                        }
                    }
                    .onChange(of: settings.scheme) { _, _ in settings.save() }
                }

                Section("输入增强与触觉") {
                    Toggle("中英/数字自动空格（盘古之白）", isOn: $settings.panguSpacing)
                    Toggle("中文智能全角标点（。，）", isOn: $settings.chinesePunctuation)
                    Toggle("离线 Emoji 候选建议", isOn: $settings.emojiSuggestions)
                    Toggle("离线颜文字建议", isOn: $settings.kaomojiSuggestions)
                    Toggle("轻度触觉反馈（Haptics）", isOn: $settings.hapticsEnabled)
                }
                .onChange(of: settings) { _, _ in
                    settings.save()
                }

                Section("声母 / 韵母模糊音") {
                    Toggle("z ↔ zh", isOn: $settings.fuzzyZzh)
                    Toggle("c ↔ ch", isOn: $settings.fuzzyCch)
                    Toggle("s ↔ sh", isOn: $settings.fuzzySsh)
                    Toggle("n ↔ l", isOn: $settings.fuzzyNl)
                    Toggle("f ↔ h", isOn: $settings.fuzzyFh)
                    Toggle("r ↔ l", isOn: $settings.fuzzyRl)
                    Toggle("an ↔ ang", isOn: $settings.fuzzyAnAng)
                    Toggle("en ↔ eng", isOn: $settings.fuzzyEnEng)
                    Toggle("in ↔ ing", isOn: $settings.fuzzyInIng)
                    Toggle("ian ↔ iang", isOn: $settings.fuzzyIanIang)
                    Toggle("uan ↔ uang", isOn: $settings.fuzzyUanUang)
                }

                Section("离线词库与隐私习惯") {
                    if let status = engineStatus {
                        LabeledContent("索引拼音键", value: "\(status.pinyinKeys)")
                        LabeledContent("词条总量", value: "\(status.wordEntries)")
                        LabeledContent("本地已学个人习惯", value: "\(status.learnedHabits)")
                    } else {
                        Text("词库在首次加载时自动挂载（零网络，mmap 只读映射）。")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }

                    Button(role: .destructive) {
                        showClearHabitsConfirm = true
                    } label: {
                        Label("清空本地学习习惯", systemImage: "eraser.fill")
                    }

                    if clearedNotice {
                        Label("已清空本地学习记录", systemImage: "checkmark.circle.fill")
                            .font(.footnote)
                            .foregroundStyle(.green)
                    }
                }
            }
            .navigationTitle("键盘设置")
            .onAppear {
                refreshEngineStatus()
            }
            .confirmationDialog(
                "确认清空本地 SQLite 个人习惯？",
                isPresented: $showClearHabitsConfirm,
                titleVisibility: .visible
            ) {
                Button("清空全部个人习惯", role: .destructive) {
                    let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.settings")
                    bridge.clearUserHabits()
                    clearedNotice = true
                    refreshEngineStatus()
                }
                Button("取消", role: .cancel) {}
            }
        }
    }

    private func refreshEngineStatus() {
        let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.settings")
        engineStatus = bridge.status()
    }
}
