import AppKit

/// Non-activating translucent HUD anchored near the text caret during offline voice dictation.
@MainActor
public final class VoiceInputPanel: NSPanel {
    public static let shared = VoiceInputPanel()

    private let dotView = NSView()
    private let levelBar = NSProgressIndicator()
    private let textLabel = NSTextField(wrappingLabelWithString: "")
    private let hintLabel = NSTextField(labelWithString: "")
    private let stack = NSStackView()
    private var flashDismissTask: Task<Void, Never>?
    private var anchorCaret: NSRect?

    private init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 320, height: 64),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: true
        )
        self.level = .popUpMenu
        self.isOpaque = false
        self.backgroundColor = .clear
        self.hasShadow = true
        self.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]

        let vibrancy = NSVisualEffectView()
        vibrancy.material = .popover
        vibrancy.blendingMode = .behindWindow
        vibrancy.state = .active
        vibrancy.wantsLayer = true
        vibrancy.layer?.cornerRadius = 11.0
        vibrancy.layer?.masksToBounds = true
        vibrancy.layer?.borderWidth = 0.5
        vibrancy.layer?.borderColor = NSColor.separatorColor.withAlphaComponent(0.35).cgColor

        dotView.wantsLayer = true
        dotView.layer?.cornerRadius = 4.5
        dotView.layer?.backgroundColor = NSColor.systemRed.cgColor
        dotView.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            dotView.widthAnchor.constraint(equalToConstant: 9),
            dotView.heightAnchor.constraint(equalToConstant: 9)
        ])

        levelBar.isIndeterminate = false
        levelBar.minValue = 0
        levelBar.maxValue = 1
        levelBar.controlSize = .mini
        levelBar.translatesAutoresizingMaskIntoConstraints = false
        levelBar.widthAnchor.constraint(equalToConstant: 56).isActive = true

        hintLabel.font = NSFont.systemFont(ofSize: 11.5, weight: .medium)
        hintLabel.textColor = .secondaryLabelColor
        hintLabel.lineBreakMode = .byTruncatingTail

        let headerRow = NSStackView(views: [dotView, levelBar, hintLabel])
        headerRow.orientation = .horizontal
        headerRow.alignment = .centerY
        headerRow.spacing = 7

        textLabel.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        textLabel.textColor = .labelColor
        textLabel.maximumNumberOfLines = 4
        textLabel.preferredMaxLayoutWidth = 360
        textLabel.isHidden = true

        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 6
        stack.edgeInsets = NSEdgeInsets(top: 9, left: 12, bottom: 9, right: 12)
        stack.translatesAutoresizingMaskIntoConstraints = false
        stack.addArrangedSubview(headerRow)
        stack.addArrangedSubview(textLabel)

        vibrancy.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: vibrancy.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: vibrancy.trailingAnchor),
            stack.topAnchor.constraint(equalTo: vibrancy.topAnchor),
            stack.bottomAnchor.constraint(equalTo: vibrancy.bottomAnchor)
        ])
        self.contentView = vibrancy
    }

    override public var canBecomeKey: Bool { false }
    override public var canBecomeMain: Bool { false }

    public func present(anchor: NSRect, hint: String) {
        flashDismissTask?.cancel()
        flashDismissTask = nil
        anchorCaret = anchor
        update(text: "", level: 0, hint: hint, isError: false, listening: true)
    }

    public func update(text: String, level: Float, hint: String, isError: Bool, listening: Bool) {
        dotView.isHidden = isError
        dotView.layer?.backgroundColor = (listening ? NSColor.systemRed : NSColor.systemOrange).cgColor
        levelBar.isHidden = !listening || isError
        levelBar.doubleValue = Double(max(0, min(1, level)))

        hintLabel.stringValue = hint
        hintLabel.textColor = isError ? .systemRed : .secondaryLabelColor

        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        textLabel.isHidden = trimmed.isEmpty
        textLabel.stringValue = trimmed

        relayoutAndOrderFront()
    }

    public func flash(message: String, anchor: NSRect?, isError: Bool) {
        if let anchor {
            anchorCaret = anchor
        }
        flashDismissTask?.cancel()
        update(text: "", level: 0, hint: message, isError: isError, listening: false)
        flashDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .seconds(2.6))
            guard !Task.isCancelled else { return }
            self?.dismiss()
        }
    }

    public func dismiss() {
        flashDismissTask?.cancel()
        flashDismissTask = nil
        anchorCaret = nil
        orderOut(nil)
    }

    private func relayoutAndOrderFront() {
        stack.layoutSubtreeIfNeeded()
        let rawSize = stack.fittingSize
        let size = NSSize(
            width: max(210, min(400, ceil(rawSize.width))),
            height: max(34, ceil(rawSize.height))
        )
        let caret = anchorCaret ?? {
            let mouse = NSEvent.mouseLocation
            return NSRect(x: mouse.x, y: mouse.y - 18, width: 1, height: 18)
        }()
        let origin = clampedOrigin(size: size, caret: caret)
        setFrame(NSRect(origin: origin, size: size), display: true)
        orderFrontRegardless()
    }

    private func clampedOrigin(size: NSSize, caret: NSRect) -> NSPoint {
        let screen = NSScreen.screens.first(where: { $0.frame.contains(caret.origin) })
            ?? NSScreen.main
        let visible = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        var x = caret.origin.x
        var y = caret.origin.y - size.height - 8
        if y < visible.minY + 8 {
            y = caret.maxY + 8
        }
        if x + size.width > visible.maxX - 8 {
            x = visible.maxX - size.width - 8
        }
        if x < visible.minX + 8 {
            x = visible.minX + 8
        }
        if y + size.height > visible.maxY - 8 {
            y = visible.maxY - size.height - 8
        }
        return NSPoint(x: round(x), y: round(y))
    }
}
