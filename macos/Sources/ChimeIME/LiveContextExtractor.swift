import AppKit
import ApplicationServices
import Carbon
import Foundation

/// Privacy-first, non-blocking macOS live context sampler for the cross-modal entity bus.
///
/// Extracts ONLY lightweight, zero-prompt hints (frontmost app name via local `NSWorkspace`, plus
/// focused window title via off-main-thread AX with an 80 ms timeout ONLY when the user has
/// already granted `AXIsProcessTrusted()`). Never reads the system clipboard in the background and
/// never triggers macOS TCC Accessibility or Pasteboard permission prompts.
///
/// Crucially, AX IPC NEVER runs synchronously on the IMK main thread inside `activateServer` —
/// calling `AXUIElementCopyAttributeValue` back into the client app (e.g. Ghostty) while the
/// client is blocked waiting for `activateServer` XPC causes a synchronous re-entrant IPC stall on
/// every tab switch!
@MainActor
public final class LiveContextExtractor {
    public static let shared = LiveContextExtractor()

    private static let axQueue = DispatchQueue(
        label: "app.tyrchen.inputmethod.Chime.liveContextAX",
        qos: .utility
    )

    private var lastSampleAt: TimeInterval = 0
    private var lastWindowTitle: String = ""
    private var lastAppName: String = ""
    private var axInFlight: Bool = false
    private var pendingActivateWork: DispatchWorkItem?

    private init() {}

    /// Schedules a coalesced, non-blocking context sample after focus/tab transitions (`80 ms`
    /// debounce) so rapid tab switching in terminals/IDEs pays zero main-thread IPC cost.
    public func scheduleAfterActivation(
        secureInput: Bool,
        sink: @escaping @MainActor (String) -> Void
    ) {
        pendingActivateWork?.cancel()
        guard !secureInput else { return }
        let work = DispatchWorkItem { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, !IsSecureEventInputEnabled() else { return }
                self.sampleAndIngest(secureInput: false, force: true, sink: sink)
            }
        }
        pendingActivateWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(80), execute: work)
    }

    /// Samples focused app name (local `NSWorkspace`) and, if Accessibility is already trusted,
    /// focused window title strictly asynchronously off the main thread (throttled to `2.0 s`
    /// unless `force == true`, and strictly bypassed whenever `secureInput == true`).
    public func sampleAndIngest(
        secureInput: Bool,
        force: Bool = false,
        sink: @escaping @MainActor (String) -> Void
    ) {
        guard !secureInput else { return }

        let now = ProcessInfo.processInfo.systemUptime
        let shouldSampleAX = !axInFlight && (force || (now - lastSampleAt >= 2.0))

        // Frontmost app name (zero-IPC local NSWorkspace read) + optional window title (async
        // off-main AX read with 80 ms timeout ONLY when `AXIsProcessTrusted()` is already true).
        if shouldSampleAX, let frontApp = NSWorkspace.shared.frontmostApplication {
            lastSampleAt = now
            if let appName = frontApp.localizedName?.trimmingCharacters(in: .whitespacesAndNewlines),
               appName.count >= 2,
               appName.count <= 64,
               appName != lastAppName
            {
                lastAppName = appName
                sink(appName)
            }
            // Only issue AX window-title IPC if the user has ALREADY granted Accessibility
            // permission. Calling `AXUIElementCopyAttributeValue` while untrusted triggers
            // macOS's scary "Device Control and Data Access" TCC prompt — an IME must NEVER
            // trigger that dialog unprompted.
            if AXIsProcessTrusted() {
                let pid = frontApp.processIdentifier
                axInFlight = true
                Self.axQueue.async { [weak self] in
                    let title = Self.readWindowTitleOffMain(pid: pid)
                    DispatchQueue.main.async {
                        guard let self else { return }
                        self.axInFlight = false
                        if let title, !title.isEmpty, title != self.lastWindowTitle {
                            self.lastWindowTitle = title
                            sink(title)
                        }
                    }
                }
            }
        }
    }

    private nonisolated static func readWindowTitleOffMain(pid: pid_t) -> String? {
        guard AXIsProcessTrusted() else { return nil }
        let appEl = AXUIElementCreateApplication(pid)
        // Strict 80 ms messaging timeout so a busy/unresponsive client never stalls the utility
        // queue or accumulates AX requests.
        AXUIElementSetMessagingTimeout(appEl, 0.08)
        var winRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            appEl,
            kAXFocusedWindowAttribute as CFString,
            &winRef
        ) == .success,
            let winRef,
            CFGetTypeID(winRef) == AXUIElementGetTypeID()
        else {
            return nil
        }
        let winEl = unsafeDowncast(winRef, to: AXUIElement.self)
        AXUIElementSetMessagingTimeout(winEl, 0.08)
        var titleRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            winEl,
            kAXTitleAttribute as CFString,
            &titleRef
        ) == .success,
            let title = titleRef as? String
        else {
            return nil
        }
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        return (trimmed.count >= 2 && trimmed.count <= 240) ? trimmed : nil
    }
}
