import UIKit

/// Pure UIKit inline voice dictation studio overlay displayed directly over `QwertyKeyboardView`
/// inside WeChat / Notes when `BackgroundVoiceDaemon` is active (`Mode B` — zero app switching,
/// zero SwiftUI to stay well under the 60 MB iOS keyboard extension Jetsam ceiling).
@MainActor
final class InlineVoiceOverlayView: UIView {
    var onStopAndTranscribe: (() -> Void)?
    var onCancel: (() -> Void)?
    var onOpenFullStudio: (() -> Void)?

    private let statusDot = UIView()
    private let statusLabel = UILabel()
    private let timerLabel = UILabel()
    private let waveformContainer = UIView()
    private var barLayers: [CALayer] = []
    private var barLevels: [CGFloat] = Array(repeating: 0.10, count: 32)

    private let cancelButton = UIButton(type: .system)
    private let stopButton = UIButton(type: .custom)
    private let fullStudioButton = UIButton(type: .system)
    private let spinner = UIActivityIndicatorView(style: .medium)

    private var currentPhase: VoiceBackgroundState.Phase = .listening
    private let impactGenerator = UIImpactFeedbackGenerator(style: .medium)

    override init(frame: CGRect) {
        super.init(frame: frame)
        setupViews()
        applyTheme()
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (self: Self, _) in
            self.applyTheme()
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    private func setupViews() {
        let statusRow = UIStackView(arrangedSubviews: [statusDot, statusLabel])
        statusRow.translatesAutoresizingMaskIntoConstraints = false
        statusRow.axis = .horizontal
        statusRow.alignment = .center
        statusRow.spacing = 7
        addSubview(statusRow)

        statusDot.translatesAutoresizingMaskIntoConstraints = false
        statusDot.layer.cornerRadius = 4

        statusLabel.font = .systemFont(ofSize: 13, weight: .medium)
        statusLabel.text = "正在原地聆听 · 音频绝不上传"

        timerLabel.translatesAutoresizingMaskIntoConstraints = false
        timerLabel.font = .monospacedDigitSystemFont(ofSize: 13, weight: .semibold)
        timerLabel.textAlignment = .center
        timerLabel.text = "00:00.0"
        addSubview(timerLabel)

        waveformContainer.translatesAutoresizingMaskIntoConstraints = false
        addSubview(waveformContainer)
        for _ in 0..<barLevels.count {
            let layer = CALayer()
            layer.cornerRadius = 2
            waveformContainer.layer.addSublayer(layer)
            barLayers.append(layer)
        }

        cancelButton.translatesAutoresizingMaskIntoConstraints = false
        cancelButton.setTitle("取消", for: .normal)
        cancelButton.titleLabel?.font = .systemFont(ofSize: 15, weight: .medium)
        cancelButton.layer.cornerRadius = 18
        cancelButton.addTarget(self, action: #selector(handleCancelTap), for: .touchUpInside)
        addSubview(cancelButton)

        stopButton.translatesAutoresizingMaskIntoConstraints = false
        stopButton.backgroundColor = UIColor(red: 0.94, green: 0.24, blue: 0.26, alpha: 1.0)
        stopButton.setTitle("  说完上屏", for: .normal)
        let stopCfg = UIImage.SymbolConfiguration(pointSize: 15, weight: .bold)
        stopButton.setImage(UIImage(systemName: "stop.fill", withConfiguration: stopCfg), for: .normal)
        stopButton.tintColor = .white
        stopButton.setTitleColor(.white, for: .normal)
        stopButton.titleLabel?.font = .systemFont(ofSize: 16, weight: .semibold)
        stopButton.layer.cornerRadius = 24
        stopButton.layer.shadowColor = UIColor.systemRed.cgColor
        stopButton.layer.shadowOpacity = 0.28
        stopButton.layer.shadowRadius = 8
        stopButton.layer.shadowOffset = CGSize(width: 0, height: 3)
        stopButton.addTarget(self, action: #selector(handleStopTap), for: .touchUpInside)
        addSubview(stopButton)

        spinner.translatesAutoresizingMaskIntoConstraints = false
        spinner.color = .white
        spinner.hidesWhenStopped = true
        stopButton.addSubview(spinner)

        fullStudioButton.translatesAutoresizingMaskIntoConstraints = false
        fullStudioButton.setTitle("极速大屏", for: .normal)
        fullStudioButton.titleLabel?.font = .systemFont(ofSize: 13, weight: .medium)
        fullStudioButton.layer.cornerRadius = 18
        fullStudioButton.addTarget(self, action: #selector(handleFullStudioTap), for: .touchUpInside)
        addSubview(fullStudioButton)

        NSLayoutConstraint.activate([
            statusDot.widthAnchor.constraint(equalToConstant: 8),
            statusDot.heightAnchor.constraint(equalToConstant: 8),

            statusRow.topAnchor.constraint(equalTo: topAnchor, constant: 12),
            statusRow.centerXAnchor.constraint(equalTo: centerXAnchor),

            timerLabel.topAnchor.constraint(equalTo: statusRow.bottomAnchor, constant: 4),
            timerLabel.centerXAnchor.constraint(equalTo: centerXAnchor),

            waveformContainer.topAnchor.constraint(equalTo: timerLabel.bottomAnchor, constant: 10),
            waveformContainer.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 24),
            waveformContainer.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -24),
            waveformContainer.heightAnchor.constraint(equalToConstant: 56),

            stopButton.topAnchor.constraint(equalTo: waveformContainer.bottomAnchor, constant: 16),
            stopButton.centerXAnchor.constraint(equalTo: centerXAnchor),
            stopButton.widthAnchor.constraint(equalToConstant: 152),
            stopButton.heightAnchor.constraint(equalToConstant: 48),

            spinner.centerXAnchor.constraint(equalTo: stopButton.centerXAnchor),
            spinner.centerYAnchor.constraint(equalTo: stopButton.centerYAnchor),

            cancelButton.centerYAnchor.constraint(equalTo: stopButton.centerYAnchor),
            cancelButton.trailingAnchor.constraint(equalTo: stopButton.leadingAnchor, constant: -14),
            cancelButton.widthAnchor.constraint(equalToConstant: 68),
            cancelButton.heightAnchor.constraint(equalToConstant: 38),

            fullStudioButton.centerYAnchor.constraint(equalTo: stopButton.centerYAnchor),
            fullStudioButton.leadingAnchor.constraint(equalTo: stopButton.trailingAnchor, constant: 14),
            fullStudioButton.widthAnchor.constraint(equalToConstant: 78),
            fullStudioButton.heightAnchor.constraint(equalToConstant: 38),
        ])
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        layoutWaveformBars()
    }

    func resetForListening() {
        currentPhase = .listening
        barLevels = Array(repeating: 0.12, count: barLevels.count)
        statusDot.backgroundColor = .systemRed
        statusLabel.text = "正在原地聆听 · 音频绝不上传"
        timerLabel.text = "00:00.0"
        stopButton.isEnabled = true
        stopButton.backgroundColor = UIColor(red: 0.94, green: 0.24, blue: 0.26, alpha: 1.0)
        stopButton.setTitle("  说完上屏", for: .normal)
        let stopCfg = UIImage.SymbolConfiguration(pointSize: 15, weight: .bold)
        stopButton.setImage(UIImage(systemName: "stop.fill", withConfiguration: stopCfg), for: .normal)
        spinner.stopAnimating()
        impactGenerator.impactOccurred()
        layoutWaveformBars()
    }

    func apply(state: VoiceBackgroundState) {
        currentPhase = state.phase
        switch state.phase {
        case .listening:
            statusDot.backgroundColor = .systemRed
            statusLabel.text = "正在原地聆听 · 音频绝不上传"
            timerLabel.text = formatDuration(state.elapsedSeconds)
            barLevels.removeFirst()
            barLevels.append(CGFloat(max(0.08, min(1.0, state.level))))
            layoutWaveformBars()
        case .decoding:
            statusDot.backgroundColor = .systemIndigo
            statusLabel.text = "正在设备端离线识别…"
            stopButton.isEnabled = false
            stopButton.backgroundColor = .systemIndigo
            stopButton.setTitle("", for: .normal)
            stopButton.setImage(nil, for: .normal)
            spinner.startAnimating()
            layoutWaveformBars()
        case .error:
            statusDot.backgroundColor = .systemOrange
            statusLabel.text = state.errorMessage ?? "语音识别失败，请重试"
            stopButton.isEnabled = true
            spinner.stopAnimating()
        case .standby, .inactive:
            break
        }
    }

    private func layoutWaveformBars() {
        let bounds = waveformContainer.bounds
        guard bounds.width > 0, bounds.height > 0 else { return }
        let count = barLayers.count
        let spacing: CGFloat = 4
        let barW = max(2.5, (bounds.width - CGFloat(count - 1) * spacing) / CGFloat(count))
        let maxH = bounds.height - 6
        let isDark = traitCollection.userInterfaceStyle == .dark
        let barColor: CGColor = {
            switch currentPhase {
            case .listening:
                return UIColor.systemBlue.cgColor
            case .decoding:
                return UIColor.systemIndigo.withAlphaComponent(0.6).cgColor
            default:
                return (isDark ? UIColor.white : UIColor.black).withAlphaComponent(0.22).cgColor
            }
        }()

        CATransaction.begin()
        CATransaction.setAnimationDuration(0.09)
        for i in 0..<count {
            let t = Double(i) / Double(max(1, count - 1))
            let envelope = CGFloat(0.35 + 0.65 * sin(Double.pi * t))
            let level = currentPhase == .listening ? barLevels[i] : 0.14
            let h = max(5, level * envelope * maxH)
            let x = CGFloat(i) * (barW + spacing)
            let y = (bounds.height - h) * 0.5
            barLayers[i].frame = CGRect(x: x, y: y, width: barW, height: h)
            barLayers[i].cornerRadius = barW * 0.5
            barLayers[i].backgroundColor = barColor
        }
        CATransaction.commit()
    }

    private func applyTheme() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        backgroundColor = isDark
            ? UIColor(white: 0.14, alpha: 0.98)
            : UIColor(red: 0.94, green: 0.95, blue: 0.97, alpha: 0.98)
        statusLabel.textColor = isDark ? .white : .label
        timerLabel.textColor = isDark ? UIColor.lightGray : UIColor.secondaryLabel
        let pillBg = isDark ? UIColor.white.withAlphaComponent(0.12) : UIColor.white.withAlphaComponent(0.90)
        cancelButton.backgroundColor = pillBg
        cancelButton.setTitleColor(isDark ? .white : .label, for: .normal)
        fullStudioButton.backgroundColor = pillBg
        fullStudioButton.setTitleColor(.systemBlue, for: .normal)
        layoutWaveformBars()
    }

    private func formatDuration(_ seconds: Double) -> String {
        let clamped = max(0, seconds)
        let mins = Int(clamped) / 60
        let secs = Int(clamped) % 60
        let tenths = Int((clamped - floor(clamped)) * 10)
        return String(format: "%02d:%02d.%d", mins, secs, tenths)
    }

    @objc private func handleStopTap() {
        impactGenerator.impactOccurred()
        onStopAndTranscribe?()
    }

    @objc private func handleCancelTap() {
        onCancel?()
    }

    @objc private func handleFullStudioTap() {
        onOpenFullStudio?()
    }
}
