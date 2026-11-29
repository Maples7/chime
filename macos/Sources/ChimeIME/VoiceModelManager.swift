import CryptoKit
import Foundation

/// On-demand offline MLX voice model pack descriptor (`Qwen3-ASR-0.6B a4e8d4`).
public struct VoiceModelPack: Sendable {
    public static let defaultPackId = "qwen3-asr-0.6b-a4e8d4-g64"
    public static let defaultDisplayName = "Qwen3-ASR-0.6B (MLX a4e8d4 离线中英双语)"
    public static let approxDownloadSizeText = "约 485 MB"
    public static let requiredFiles = [
        "model.safetensors",
        "voice_config.json",
        "vocab.json",
        "merges.txt"
    ]

    public let rootDirectory: URL
    public let packDirectory: URL

    public init(rootDirectory: URL, packId: String = VoiceModelPack.defaultPackId) {
        self.rootDirectory = rootDirectory
        self.packDirectory = rootDirectory.appendingPathComponent(packId, isDirectory: true)
    }

    private struct VersionMeta: Codable {
        let version: String
    }

    public var isInstalled: Bool {
        Self.isValidPackDirectory(packDirectory)
    }

    /// Installed semantic version of the local voice model pack (`nil` if not installed).
    public var installedVersion: String? {
        guard isInstalled else { return nil }
        let metaURL = packDirectory.appendingPathComponent("version.json")
        if let data = try? Data(contentsOf: metaURL),
           let meta = try? JSONDecoder().decode(VersionMeta.self, from: data),
           !meta.version.isEmpty
        {
            return meta.version
        }
        return "0.19.0"
    }

    public func writeInstalledVersion(_ version: String) {
        if let data = try? JSONEncoder().encode(VersionMeta(version: version)) {
            try? data.write(to: packDirectory.appendingPathComponent("version.json"), options: .atomic)
        }
    }

    public static func isValidPackDirectory(_ dir: URL) -> Bool {
        requiredFiles.allSatisfy { name in
            let url = dir.appendingPathComponent(name)
            let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return vals?.isRegularFile == true && (vals?.fileSize ?? 0) > 0
        }
    }

    /// Total bytes occupied under `voice-models/` (including any staging leftovers or imported packs).
    public var totalDiskUsageBytes: UInt64 {
        Self.directorySizeBytes(rootDirectory)
    }

    public static func directorySizeBytes(_ dir: URL) -> UInt64 {
        guard let enumerator = FileManager.default.enumerator(
            at: dir,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: UInt64 = 0
        for case let fileURL as URL in enumerator {
            if let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               vals.isRegularFile == true,
               let size = vals.fileSize,
               size > 0
            {
                total += UInt64(size)
            }
        }
        return total
    }

    public static func formatByteCount(_ bytes: UInt64) -> String {
        if bytes == 0 {
            return "0 MB"
        }
        let mb = Double(bytes) / 1_000_000.0
        if mb >= 1000.0 {
            return String(format: "%.2f GB", mb / 1000.0)
        }
        return String(format: "%.1f MB", mb)
    }

    /// Removes the entire `voice-models/` root directory so disabling voice reclaims 100% of disk.
    public func removeAll() throws {
        let fm = FileManager.default
        if fm.fileExists(atPath: rootDirectory.path) {
            try fm.removeItem(at: rootDirectory)
        }
    }

    /// Atomically installs a verified local directory containing the 4 pack files.
    public func installFromLocalDirectory(_ sourceDir: URL) throws {
        guard Self.isValidPackDirectory(sourceDir) else {
            throw NSError(
                domain: "ChimeVoice",
                code: 10,
                userInfo: [NSLocalizedDescriptionKey: "所选目录缺少必需的语音模型文件（model.safetensors / voice_config.json / vocab.json / merges.txt）。"]
            )
        }
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let staging = rootDirectory.appendingPathComponent(".import-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        for name in Self.requiredFiles {
            try fm.copyItem(
                at: sourceDir.appendingPathComponent(name),
                to: staging.appendingPathComponent(name)
            )
        }
        if fm.fileExists(atPath: packDirectory.path) {
            try fm.removeItem(at: packDirectory)
        }
        try fm.moveItem(at: staging, to: packDirectory)
    }

    /// Downloads a `.zip` voice pack with zero cookies, verifies optional SHA-256, unpacks on the
    /// same filesystem, verifies all required files, and publishes atomically.
    public func downloadArchive(
        from archiveURL: URL,
        expectedSha256: String?,
        progress: @escaping @Sendable (String) async -> Void
    ) async throws {
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)

        let cfg = URLSessionConfiguration.ephemeral
        cfg.httpShouldSetCookies = false
        cfg.httpCookieAcceptPolicy = .never
        cfg.urlCredentialStorage = nil
        cfg.urlCache = nil
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = 1800
        let session = URLSession(configuration: cfg)
        defer { session.invalidateAndCancel() }

        await progress("正在连接下载源获取 \(Self.defaultDisplayName)…")
        let (tmpZip, response) = try await session.download(from: archiveURL)
        defer { try? fm.removeItem(at: tmpZip) }

        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw NSError(
                domain: "ChimeVoice",
                code: 11,
                userInfo: [NSLocalizedDescriptionKey: "语音模型下载失败（HTTP \(status)），请稍后重试或选择本地目录导入。"]
            )
        }
        try Task.checkCancellation()

        if let expected = expectedSha256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !expected.isEmpty
        {
            await progress("正在校验 SHA-256 完整性签名…")
            let actual = try Self.sha256Hex(of: tmpZip)
            guard actual == expected else {
                throw NSError(
                    domain: "ChimeVoice",
                    code: 12,
                    userInfo: [NSLocalizedDescriptionKey: "安全拦截：语音模型 SHA-256 校验失败，已中止安装。"]
                )
            }
        }
        try Task.checkCancellation()

        let staging = rootDirectory.appendingPathComponent(".partial-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }

        await progress("正在解压离线语音模型到本地…")
        let ditto = Process()
        ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        ditto.arguments = ["-x", "-k", tmpZip.path, staging.path]
        try ditto.run()
        ditto.waitUntilExit()
        guard ditto.terminationStatus == 0 else {
            throw NSError(
                domain: "ChimeVoice",
                code: 13,
                userInfo: [NSLocalizedDescriptionKey: "解压语音模型归档失败。"]
            )
        }
        try Task.checkCancellation()

        // Support either flat archive or single top-level folder archive.
        let candidateDir: URL
        if Self.isValidPackDirectory(staging) {
            candidateDir = staging
        } else if let nested = (try? fm.contentsOfDirectory(
            at: staging,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ))?.first(where: { Self.isValidPackDirectory($0) }) {
            candidateDir = nested
        } else {
            throw NSError(
                domain: "ChimeVoice",
                code: 14,
                userInfo: [NSLocalizedDescriptionKey: "语音模型压缩包结构不完整，缺少必要权重文件。"]
            )
        }

        if fm.fileExists(atPath: packDirectory.path) {
            try fm.removeItem(at: packDirectory)
        }
        try fm.moveItem(at: candidateDir, to: packDirectory)
    }

    private static func sha256Hex(of fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1024 * 1024), !chunk.isEmpty {
            try Task.checkCancellation()
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// `@MainActor` observable state backing the Voice Settings tab for on-demand download & cleanup.
@MainActor
public final class VoiceModelManager: ObservableObject {
    public static let shared = VoiceModelManager()

    public let pack: VoiceModelPack
    @Published public private(set) var installed: Bool
    @Published public private(set) var installedVersion: String?
    @Published public private(set) var diskUsageBytes: UInt64
    @Published public private(set) var progressMessage: String?
    @Published public private(set) var errorMessage: String?

    private var downloadTask: Task<Void, Never>?

    private init() {
        let support = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first?
            .appendingPathComponent("Chime/voice-models", isDirectory: true)
            ?? URL(fileURLWithPath: NSHomeDirectory())
                .appendingPathComponent("Library/Application Support/Chime/voice-models", isDirectory: true)
        let pack = VoiceModelPack(rootDirectory: support)
        self.pack = pack
        self.installed = pack.isInstalled
        self.installedVersion = pack.installedVersion
        self.diskUsageBytes = pack.totalDiskUsageBytes
    }

    public var formattedDiskUsage: String {
        VoiceModelPack.formatByteCount(diskUsageBytes)
    }

    public func availableUpdateVersion(manifest: ChimeReleaseManifest?) -> String? {
        guard installed, let localVer = installedVersion, let remoteVer = manifest?.voice_model_version, !remoteVer.isEmpty else {
            return nil
        }
        return ChimeUpdateManager.isVersionNewer(remoteVer, than: localVer) ? remoteVer : nil
    }

    public func refresh() {
        installed = pack.isInstalled
        installedVersion = pack.installedVersion
        diskUsageBytes = pack.totalDiskUsageBytes
    }

    public func downloadOfficialPack() {
        guard downloadTask == nil else { return }
        errorMessage = nil
        progressMessage = "正在获取官方语音模型清单…"

        let targetPack = pack
        downloadTask = Task {
            if ChimeUpdateManager.shared.latestManifest == nil {
                await ChimeUpdateManager.shared.refreshManifest(userInitiated: false)
            }
            let manifest = ChimeUpdateManager.shared.latestManifest
            let urlString = manifest?.voice_pack_url
                ?? "https://github.com/tyrchen/chime/releases/latest/download/chime-voice-\(VoiceModelPack.defaultPackId).zip"
            let expectedSha = manifest?.voice_pack_sha256
            let targetVersion = manifest?.effectiveVoiceModelVersion ?? "0.19.0"

            guard let url = URL(string: urlString) else {
                self.progressMessage = nil
                self.errorMessage = "无效的语音模型下载地址。"
                self.downloadTask = nil
                return
            }

            do {
                ChimeVoiceController.shared.shutdownWorker()
                try await targetPack.downloadArchive(from: url, expectedSha256: expectedSha) { msg in
                    await MainActor.run {
                        self.progressMessage = msg
                    }
                }
                targetPack.writeInstalledVersion(targetVersion)
            } catch {
                if !Task.isCancelled {
                    self.errorMessage = error.localizedDescription
                }
            }
            self.refresh()
            self.progressMessage = nil
            self.downloadTask = nil
        }
    }

    public func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        progressMessage = nil
        refresh()
    }

    public func importFromLocalDirectory(_ url: URL) {
        guard downloadTask == nil else { return }
        errorMessage = nil
        do {
            try pack.installFromLocalDirectory(url)
        } catch {
            errorMessage = error.localizedDescription
        }
        refresh()
    }

    /// Stops any warm voice worker immediately and deletes 100% of downloaded voice files.
    public func removeAllModels() {
        cancelDownload()
        ChimeVoiceController.shared.shutdownWorker()
        errorMessage = nil
        do {
            try pack.removeAll()
        } catch {
            errorMessage = error.localizedDescription
        }
        refresh()
    }
}
