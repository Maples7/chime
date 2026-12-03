import SwiftUI
import UniformTypeIdentifiers

private extension UTType {
    static let chimeSync = UTType(exportedAs: "app.tyrchen.chime.sync", conformingTo: .json)
}

/// Keyboard preferences synchronized to `group.app.tyrchen.chime` (`DES-359 §3.1`).
struct SettingsView: View {
    @Binding var settings: ChimeSharedSettings
    @ObservedObject var microModelStore: MicroModelStore
    var syncGeneration: Int = 0

    @State private var engineStatus: ChimeEngineStatus?
    @State private var showClearHabitsConfirm: Bool = false
    @State private var clearedNotice: Bool = false
    @State private var calibrationResetNotice: Bool = false
    @State private var showSyncImporter: Bool = false
    @State private var syncStatusMessage: String?
    @State private var syncStatusIsError: Bool = false
    @State private var exportedSyncURL: URL?
    @State private var cloudSync = CloudSyncManager.shared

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

                    Button {
                        resetTouchCalibration()
                    } label: {
                        Label("重置 2D 触控偏移校准", systemImage: "hand.tap")
                    }

                    if calibrationResetNotice {
                        Label("已重置 2D 触控偏移校准", systemImage: "checkmark.circle.fill")
                            .font(.footnote)
                            .foregroundStyle(.green)
                    }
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

                Section {
                    if !microModelStore.isSupportedOnCurrentOS {
                        Label("需要 iOS 18 及以上系统以启用 CoreML ANE 状态化神经重排", systemImage: "cpu")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    } else {
                        switch microModelStore.state {
                        case .notInstalled:
                            Button {
                                Task { await microModelStore.startDownload() }
                            } label: {
                                Label("下载超轻神经重排模型 (Chime-iOS-4L · ~6 MB)", systemImage: "arrow.down.circle")
                            }
                        case .checkingManifest:
                            HStack {
                                ProgressView()
                                Text("正在检查模型清单…").font(.footnote).foregroundStyle(.secondary)
                            }
                        case .downloading(let progress, _, _):
                            VStack(alignment: .leading, spacing: 6) {
                                ProgressView(value: progress)
                                HStack {
                                    Text("下载中 \(Int(progress * 100))%")
                                        .font(.footnote)
                                        .foregroundStyle(.secondary)
                                    Spacer()
                                    Button("取消") { microModelStore.cancelDownload() }
                                        .font(.footnote)
                                }
                            }
                        case .verifyingSHA256:
                            HStack {
                                ProgressView()
                                Text("正在校验 SHA-256…").font(.footnote).foregroundStyle(.secondary)
                            }
                        case .extracting:
                            HStack {
                                ProgressView()
                                Text("正在解压安装…").font(.footnote).foregroundStyle(.secondary)
                            }
                        case .installed(let version, _):
                            LabeledContent("模型状态", value: "已安装 v\(version)（\(microModelStore.formattedDiskUsage)）")
                            Button(role: .destructive) {
                                microModelStore.deleteInstalledModel()
                            } label: {
                                Label("移除超轻神经模型（释放空间）", systemImage: "trash")
                            }
                        case .failed(let message):
                            Label(message, systemImage: "exclamationmark.triangle.fill")
                                .font(.footnote)
                                .foregroundStyle(.orange)
                            Button("重试下载") {
                                Task { await microModelStore.startDownload() }
                            }
                        }
                    }
                } header: {
                    Text("端侧神经整句重排（CoreML ANE）")
                } footer: {
                    Text("打开 App 时自动检查并下载/更新 4-bit 微型神经模型（~6–8 MB），仅在 Apple Neural Engine 运行 Top-12 + 句中束引导整句重排（~1.6–3 ms），低内存时自动无缝退回纯词库解码；手动移除后不再自动下载。")
                }

                Section {
                    if let status = engineStatus {
                        LabeledContent("索引拼音键", value: "\(status.pinyinKeys)")
                        LabeledContent("词条总量", value: "\(status.wordEntries)")
                        LabeledContent("本地已学个人习惯", value: "\(status.learnedHabits)")
                    } else {
                        Text("词库在首次加载时自动挂载（零网络，mmap 只读映射）。")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }

                    Toggle(
                        "iCloud 私有词库自动同步（Mac ↔ iPhone）",
                        isOn: Binding(
                            get: { cloudSync.isEnabled },
                            set: { cloudSync.isEnabled = $0 }
                        )
                    )

                    Button {
                        cloudSync.syncNow()
                    } label: {
                        HStack {
                            Label("立即同步", systemImage: "icloud.and.arrow.up")
                            Spacer()
                            if cloudSync.isSyncing {
                                ProgressView()
                            }
                        }
                    }
                    .disabled(!cloudSync.isEnabled || cloudSync.isSyncing)

                    if !cloudSync.lastStatusMessage.isEmpty || cloudSync.lastSyncDate != nil {
                        VStack(alignment: .leading, spacing: 2) {
                            if !cloudSync.lastStatusMessage.isEmpty {
                                Label(
                                    cloudSync.lastStatusMessage,
                                    systemImage: cloudSync.lastStatusIsError
                                        ? "exclamationmark.triangle.fill"
                                        : "icloud.fill"
                                )
                                .font(.footnote)
                                .foregroundStyle(cloudSync.lastStatusIsError ? .orange : .secondary)
                            }
                            if let lastSync = cloudSync.lastSyncDate {
                                Text("上次同步：\(lastSync.formatted(date: .abbreviated, time: .shortened))")
                                    .font(.caption2)
                                    .foregroundStyle(.tertiary)
                            }
                        }
                    }

                    Button {
                        showSyncImporter = true
                    } label: {
                        Label("从文件 / AirDrop 导入词库 (.chimesync)", systemImage: "square.and.arrow.down")
                    }

                    if let exportURL = exportedSyncURL {
                        ShareLink(item: exportURL) {
                            Label("导出个人词库（AirDrop 到 Mac）", systemImage: "square.and.arrow.up")
                        }
                    } else {
                        Button {
                            prepareExportSnapshot()
                        } label: {
                            Label("准备导出个人词库 (.chimesync)", systemImage: "square.and.arrow.up")
                        }
                    }

                    if let msg = syncStatusMessage {
                        Label(msg, systemImage: syncStatusIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                            .font(.footnote)
                            .foregroundStyle(syncStatusIsError ? .orange : .green)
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
                } header: {
                    Text("离线词库与跨设备同步")
                } footer: {
                    Text("从 Mac 通过 AirDrop 发送 .chimesync 文件到 iPhone 并选择用 Chime 打开，即可无损增量合并个人高频词与上下文连词（绝不包含原始日志或录音）。")
                }
            }
            .navigationTitle("键盘设置")
            .onAppear {
                refreshEngineStatus()
                prepareExportSnapshot()
                microModelStore.refreshInstalledState()
            }
            .task {
                await microModelStore.fetchManifest()
            }
            .onChange(of: syncGeneration) { _, _ in
                refreshEngineStatus()
                prepareExportSnapshot()
            }
            .onChange(of: cloudSync.syncCompletedGeneration) { _, _ in
                refreshEngineStatus()
                prepareExportSnapshot()
            }
            .fileImporter(
                isPresented: $showSyncImporter,
                allowedContentTypes: [.chimeSync, .json],
                allowsMultipleSelection: false
            ) { result in
                handleImportedSyncFile(result)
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
                    syncStatusMessage = nil
                    refreshEngineStatus()
                    prepareExportSnapshot()
                }
                Button("取消", role: .cancel) {}
            }
        }
    }

    private func resetTouchCalibration() {
        let defaults = ChimeAppGroup.sharedDefaults
        defaults.removeObject(forKey: "touchCalibrationV1")
        defaults.synchronize()
        ChimeDarwinNotifier.post(ChimeAppGroup.settingsChangedNotificationName)
        calibrationResetNotice = true
    }

    private func refreshEngineStatus() {
        let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.settings")
        engineStatus = bridge.status()
    }

    private func prepareExportSnapshot() {
        let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.settings")
        guard let data = bridge.exportUserSyncData() else {
            exportedSyncURL = nil
            return
        }
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd"
        let filename = "Chime-iPhone-词库-\(formatter.string(from: Date())).chimesync"
        let outURL = FileManager.default.temporaryDirectory.appendingPathComponent(filename)
        do {
            try data.write(to: outURL, options: .atomic)
            exportedSyncURL = outURL
        } catch {
            exportedSyncURL = nil
        }
    }

    private func handleImportedSyncFile(_ result: Result<[URL], Error>) {
        switch result {
        case .failure(let error):
            syncStatusIsError = true
            syncStatusMessage = "选择文件失败：\(error.localizedDescription)"
        case .success(let urls):
            guard let url = urls.first else { return }
            let accessed = url.startAccessingSecurityScopedResource()
            defer {
                if accessed { url.stopAccessingSecurityScopedResource() }
            }
            do {
                let data = try Data(contentsOf: url)
                let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.sync")
                if let report = bridge.importUserSyncData(data) {
                    syncStatusIsError = false
                    syncStatusMessage = "已合并 \(report.habitsMerged) 条个人词习惯、\(report.bigramsMerged) 条连词（累计 \(report.totalHabits) 条）"
                    clearedNotice = false
                    refreshEngineStatus()
                    prepareExportSnapshot()
                } else {
                    syncStatusIsError = true
                    syncStatusMessage = "无法解析同步文件，请确认是有效的 .chimesync 文件。"
                }
            } catch {
                syncStatusIsError = true
                syncStatusMessage = "读取同步文件失败：\(error.localizedDescription)"
            }
        }
    }
}
