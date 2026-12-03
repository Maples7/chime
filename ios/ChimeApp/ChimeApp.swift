import SwiftUI

/// Host application entry point for Chime on iOS (`DES-359 §3.1`).
///
/// Handles `chime://dictate` deep links launched from `ChimeKeyboard.appex` and coordinates
/// App Group settings, on-demand voice model management, and foreground offline dictation.
@main
struct ChimeIOSApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @State private var settings = ChimeSharedSettings.load()
    @State private var modelStore = VoiceModelStore()
    @StateObject private var microModelStore = MicroModelStore()
    @State private var showDictationSheet = false
    @State private var autoStartDictation = false
    @State private var keepaliveModeBanner = false
    @State private var scratchpadText = ""
    @State private var syncAlertTitle = ""
    @State private var syncAlertMessage = ""
    @State private var showSyncAlert = false
    @State private var syncGeneration = 0

    var body: some Scene {
        WindowGroup {
            TabView {
                SetupView(
                    scratchpadText: $scratchpadText,
                    settings: settings,
                    onOpenDictation: {
                        autoStartDictation = false
                        showDictationSheet = true
                    }
                )
                .tabItem {
                    Label("开始使用", systemImage: "keyboard")
                }

                SettingsView(
                    settings: $settings,
                    microModelStore: microModelStore,
                    syncGeneration: syncGeneration
                )
                    .tabItem {
                        Label("键盘设置", systemImage: "slider.horizontal.3")
                    }

                VoiceSettingsView(
                    settings: $settings,
                    modelStore: modelStore,
                    onOpenDictation: {
                        autoStartDictation = false
                        showDictationSheet = true
                    }
                )
                .tabItem {
                    Label("离线语音", systemImage: "mic.fill")
                }
            }
            .sheet(isPresented: $showDictationSheet) {
                DictationSheetView(
                    modelStore: modelStore,
                    settings: settings,
                    autoStart: autoStartDictation,
                    keepaliveHintVisible: keepaliveModeBanner,
                    onCommittedLocally: { text in
                        if !scratchpadText.isEmpty && !scratchpadText.hasSuffix("\n") {
                            scratchpadText.append(" ")
                        }
                        scratchpadText.append(text)
                    }
                )
            }
            .alert(syncAlertTitle, isPresented: $showSyncAlert) {
                Button("好的", role: .cancel) {}
            } message: {
                Text(syncAlertMessage)
            }
            .onOpenURL { url in
                handleIncomingURL(url)
            }
            .onChange(of: scenePhase) { _, newPhase in
                if newPhase == .active {
                    CloudSyncManager.shared.syncIfEnabled()
                    Task { await microModelStore.autoCheckAndInstallIfNeeded() }
                } else if newPhase == .background {
                    CloudSyncManager.shared.scheduleBackgroundRefresh()
                    BackgroundVoiceDaemon.shared.resumeKeepaliveIfNeeded()
                }
            }
            .task {
                CloudSyncManager.shared.syncIfEnabled()
                await microModelStore.autoCheckAndInstallIfNeeded()
            }
        }
    }

    private func handleIncomingURL(_ url: URL) {
        if url.isFileURL {
            importSyncFileURL(url)
            return
        }
        guard url.scheme?.lowercased() == "chime" else { return }
        if url.host?.lowercased() == "dictate" || url.path.lowercased().contains("dictate") {
            settings = ChimeSharedSettings.load()
            let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
            let isKeepalive = comps?.queryItems?.first(where: { $0.name == "mode" })?.value == "keepalive"
            keepaliveModeBanner = isKeepalive
            autoStartDictation = true
            showDictationSheet = true
        }
    }

    private func importSyncFileURL(_ url: URL) {
        let accessed = url.startAccessingSecurityScopedResource()
        defer {
            if accessed {
                url.stopAccessingSecurityScopedResource()
            }
            if url.path.contains("/Documents/Inbox/") {
                try? FileManager.default.removeItem(at: url)
            }
        }
        do {
            let data = try Data(contentsOf: url)
            let bridge = ChimeEngineBridge(appBundleID: "app.tyrchen.chime.sync")
            if let report = bridge.importUserSyncData(data) {
                syncGeneration += 1
                syncAlertTitle = "个人词库同步完成"
                syncAlertMessage = "已无损合并 \(report.habitsMerged) 条个人高频词、\(report.bigramsMerged) 条上下文连词、\(report.appAffinityMerged) 条应用偏好（当前累计 \(report.totalHabits) 条个人习惯），已实时同步至 Chime 键盘。"
            } else {
                syncAlertTitle = "导入失败"
                syncAlertMessage = "文件不是有效的 Chime 词库同步包（.chimesync）。"
            }
        } catch {
            syncAlertTitle = "读取同步文件失败"
            syncAlertMessage = error.localizedDescription
        }
        showSyncAlert = true
    }
}
