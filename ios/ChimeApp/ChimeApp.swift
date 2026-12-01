import SwiftUI

/// Host application entry point for Chime on iOS (`DES-359 §3.1`).
///
/// Handles `chime://dictate` deep links launched from `ChimeKeyboard.appex` and coordinates
/// App Group settings, on-demand voice model management, and foreground offline dictation.
@main
struct ChimeIOSApp: App {
    @State private var settings = ChimeSharedSettings.load()
    @State private var modelStore = VoiceModelStore()
    @State private var showDictationSheet = false
    @State private var autoStartDictation = false
    @State private var scratchpadText = ""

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

                SettingsView(settings: $settings)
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
                    onCommittedLocally: { text in
                        if !scratchpadText.isEmpty && !scratchpadText.hasSuffix("\n") {
                            scratchpadText.append(" ")
                        }
                        scratchpadText.append(text)
                    }
                )
            }
            .onOpenURL { url in
                handleIncomingURL(url)
            }
        }
    }

    private func handleIncomingURL(_ url: URL) {
        guard url.scheme?.lowercased() == "chime" else { return }
        if url.host?.lowercased() == "dictate" || url.path.lowercased().contains("dictate") {
            settings = ChimeSharedSettings.load()
            autoStartDictation = true
            showDictationSheet = true
        }
    }
}
