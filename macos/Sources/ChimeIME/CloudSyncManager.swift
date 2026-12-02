import Compression
import Foundation
import os

private let cloudSyncLog = Logger(subsystem: "app.tyrchen.inputmethod.Chime", category: "icloud-sync")

/// Opt-in macOS iCloud Drive user-habit sync (`iCloud.app.tyrchen.chime`,
/// `Documents/devices/<device_uuid>.chimesync`).
///
/// Privacy & TCC safety invariants:
/// - Default OFF (`chime.icloud_sync_enabled == false`).
/// - Strictly uses `FileManager.default.url(forUbiquityContainerIdentifier: "iCloud.app.tyrchen.chime")`
///   ONLY when enabled; NEVER falls back to raw `~/Library/Mobile Documents/` (zero macOS TCC
///   prompts).
/// - Uses `NSFileCoordinator` to write exclusively to this Mac's own `devices/<device_uuid>.chimesync`
///   snapshot and merge all peer `devices/*.chimesync` files via `ChimeEngineBridge.shared`.
@MainActor
public final class CloudSyncManager: ObservableObject {
    public static let shared = CloudSyncManager()

    public static let containerIdentifier = "iCloud.app.tyrchen.chime"
    public static let enabledDefaultsKey = "chime.icloud_sync_enabled"
    public static let deviceUUIDDefaultsKey = "chime.icloud_device_uuid"
    public static let lastSyncDateDefaultsKey = "chime.icloud_last_sync_date"

    @Published public var isEnabled: Bool {
        didSet {
            UserDefaults.standard.set(isEnabled, forKey: Self.enabledDefaultsKey)
            if isEnabled {
                startPeriodicSyncIfEnabled()
                Task { await syncNow() }
            } else {
                stopPeriodicSync()
                isContainerAvailable = false
                statusMessage = "已关闭 iCloud 词库同步（默认关闭）"
            }
        }
    }

    @Published public private(set) var isSyncing: Bool = false
    @Published public private(set) var isContainerAvailable: Bool = false
    @Published public private(set) var statusMessage: String
    @Published public private(set) var lastSyncDate: Date?
    @Published public private(set) var discoveredPeerCount: Int = 0
    @Published public private(set) var lastMergedReport: ChimeEngineBridge.UserSyncImportReport?

    public let deviceUUID: String

    private var periodicTask: Task<Void, Never>?

    private init() {
        let defaults = UserDefaults.standard
        if let existing = defaults.string(forKey: Self.deviceUUIDDefaultsKey), !existing.isEmpty {
            self.deviceUUID = existing
        } else {
            let fresh = UUID().uuidString.lowercased()
            defaults.set(fresh, forKey: Self.deviceUUIDDefaultsKey)
            self.deviceUUID = fresh
        }

        let enabled = defaults.bool(forKey: Self.enabledDefaultsKey)
        self.isEnabled = enabled
        self.lastSyncDate = defaults.object(forKey: Self.lastSyncDateDefaultsKey) as? Date
        self.statusMessage = enabled
            ? "等待同步 iCloud 个人词库…"
            : "已关闭 iCloud 词库同步（默认关闭）"
    }

    /// Starts periodic background sync (`15 min` cadence) strictly when opt-in `isEnabled == true`.
    public func startPeriodicSyncIfEnabled() {
        guard isEnabled else { return }
        if periodicTask != nil { return }
        periodicTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(900))
                guard !Task.isCancelled, let self, self.isEnabled else { break }
                await self.syncNow()
            }
        }
    }

    /// Cancels the periodic background sync timer.
    public func stopPeriodicSync() {
        periodicTask?.cancel()
        periodicTask = nil
    }

    /// Runs one full coordinated bidirectional sync cycle:
    /// 1. Resolves the iCloud ubiquity container strictly via
    ///    `FileManager.default.url(forUbiquityContainerIdentifier:)` (zero raw path fallback!).
    /// 2. Exports this Mac's habits via `ChimeEngineBridge.shared.exportUserSyncData()` and writes
    ///    atomically to `Documents/devices/<device_uuid>.chimesync` under `NSFileCoordinator`.
    /// 3. Reads all peer `Documents/devices/*.chimesync` snapshots under `NSFileCoordinator` and
    ///    merges them via `ChimeEngineBridge.shared.importUserSyncData(_:)`.
    public func syncNow() async {
        guard isEnabled else {
            statusMessage = "已关闭 iCloud 词库同步（默认关闭）"
            isContainerAvailable = false
            return
        }
        guard !isSyncing else { return }

        isSyncing = true
        statusMessage = "正在连接 iCloud Drive 容器…"
        defer { isSyncing = false }

        // Export local user sync payload on @MainActor before touching file I/O off the main thread.
        guard let exportPayload = ChimeEngineBridge.shared.exportUserSyncData() else {
            statusMessage = "导出本地个人词库失败，请稍后重试。"
            return
        }

        let myDeviceId = deviceUUID
        let containerId = Self.containerIdentifier

        let ioResult: CoordinatedSyncIO = await Task.detached(priority: .utility) {
            Self.performCoordinatedIO(
                containerIdentifier: containerId,
                deviceUUID: myDeviceId,
                localExportPayload: exportPayload
            )
        }.value

        switch ioResult {
        case .containerUnavailable:
            isContainerAvailable = false
            discoveredPeerCount = 0
            statusMessage = "iCloud Drive 容器不可用（未登录 iCloud 或当前构建未启用 iCloud 权限）。"
            cloudSyncLog.info("iCloud container \(containerId, privacy: .public) unavailable")
        case .failed(let message):
            statusMessage = "iCloud 同步失败：\(message)"
            cloudSyncLog.error("iCloud sync I/O error: \(message, privacy: .public)")
        case .success(let peerPayloads, let pendingDownloads):
            isContainerAvailable = true
            discoveredPeerCount = peerPayloads.count + pendingDownloads

            var totalHabitsMerged = 0
            var totalBigramsMerged = 0
            var totalAffinityMerged = 0
            var totalNegMerged = 0
            var latestTotalHabits = 0

            for data in peerPayloads {
                if let report = ChimeEngineBridge.shared.importUserSyncData(data) {
                    totalHabitsMerged += report.habits_merged
                    totalBigramsMerged += report.bigrams_merged
                    totalAffinityMerged += report.app_affinity_merged
                    totalNegMerged += report.negative_feedback_merged
                    latestTotalHabits = max(latestTotalHabits, report.total_habits)
                }
            }

            let aggregate = ChimeEngineBridge.UserSyncImportReport(
                habits_merged: totalHabitsMerged,
                bigrams_merged: totalBigramsMerged,
                app_affinity_merged: totalAffinityMerged,
                negative_feedback_merged: totalNegMerged,
                total_habits: latestTotalHabits
            )
            lastMergedReport = aggregate

            let now = Date()
            lastSyncDate = now
            UserDefaults.standard.set(now, forKey: Self.lastSyncDateDefaultsKey)

            if pendingDownloads > 0 {
                statusMessage = "已上传本机词库，另有 \(pendingDownloads) 台设备数据正在从 iCloud 下载…"
            } else if peerPayloads.isEmpty {
                statusMessage = "已上传本机个人词库至 iCloud（暂无其他设备）"
            } else {
                statusMessage = "同步完成：已合并 \(peerPayloads.count) 台设备（词条 +\(totalHabitsMerged)，二元 +\(totalBigramsMerged)）"
            }
        }
    }

    // MARK: - Coordinated Off-Main-Thread Container I/O

    private enum CoordinatedSyncIO: Sendable {
        case containerUnavailable
        case failed(String)
        case success(peerPayloads: [Data], pendingDownloads: Int)
    }

    private nonisolated static func performCoordinatedIO(
        containerIdentifier: String,
        deviceUUID: String,
        localExportPayload: Data
    ) -> CoordinatedSyncIO {
        let fm = FileManager.default
        // STRICT TCC RULE: exclusively query Apple's ubiquity container API; NEVER fall back to
        // raw `~/Library/Mobile Documents/` paths.
        guard let containerURL = fm.url(forUbiquityContainerIdentifier: containerIdentifier) else {
            return .containerUnavailable
        }

        let devicesDir = containerURL
            .appendingPathComponent("Documents", isDirectory: true)
            .appendingPathComponent("devices", isDirectory: true)

        do {
            try fm.createDirectory(at: devicesDir, withIntermediateDirectories: true)
        } catch {
            return .failed("无法创建 iCloud 同步目录：\(error.localizedDescription)")
        }

        let ownFileName = "\(deviceUUID).chimesync"
        let ownFileURL = devicesDir.appendingPathComponent(ownFileName, isDirectory: false)

        // 1. Write exclusively to `devices/<device_uuid>.chimesync` via NSFileCoordinator.
        var coordinatorError: NSError?
        var writeError: Error?
        let coordinator = NSFileCoordinator(filePresenter: nil)
        coordinator.coordinate(writingItemAt: ownFileURL, options: .forReplacing, error: &coordinatorError) { targetURL in
            do {
                try localExportPayload.write(to: targetURL, options: .atomic)
            } catch {
                writeError = error
            }
        }
        if let err = coordinatorError ?? writeError {
            return .failed("写入本机同步快照失败：\(err.localizedDescription)")
        }

        // 2. Discover and read all peer `devices/*.chimesync` snapshots via NSFileCoordinator.
        let entries: [URL]
        do {
            entries = try fm.contentsOfDirectory(
                at: devicesDir,
                includingPropertiesForKeys: [
                    .isRegularFileKey,
                    .ubiquitousItemDownloadingStatusKey
                ],
                options: []
            )
        } catch {
            return .failed("列举 iCloud 设备快照失败：\(error.localizedDescription)")
        }

        var peerPayloads: [Data] = []
        var pendingDownloads = 0

        for url in entries {
            let name = url.lastPathComponent
            if name == ownFileName {
                continue
            }

            // Trigger download for evicted `.icloud` placeholder files belonging to peer devices.
            if name.hasPrefix(".")
                && (name.hasSuffix(".chimesync.icloud") || name.hasSuffix(".chimesync.gz.icloud"))
            {
                try? fm.startDownloadingUbiquitousItem(at: url)
                pendingDownloads += 1
                continue
            }

            let isSyncFile = !name.hasPrefix(".")
                && (name.hasSuffix(".chimesync") || name.hasSuffix(".chimesync.gz"))
            guard isSyncFile else {
                continue
            }

            if let vals = try? url.resourceValues(forKeys: [.ubiquitousItemDownloadingStatusKey]),
               vals.ubiquitousItemDownloadingStatus == .notDownloaded
            {
                try? fm.startDownloadingUbiquitousItem(at: url)
                pendingDownloads += 1
                continue
            }

            var readCoordError: NSError?
            var peerData: Data?
            coordinator.coordinate(readingItemAt: url, options: .withoutChanges, error: &readCoordError) { readableURL in
                peerData = try? Data(contentsOf: readableURL)
            }
            if let raw = peerData, !raw.isEmpty {
                let decoded = Self.decodePeerPayload(raw)
                if !decoded.isEmpty {
                    peerPayloads.append(decoded)
                }
            }
        }

        return .success(peerPayloads: peerPayloads, pendingDownloads: pendingDownloads)
    }

    /// Accepts raw JSON `.chimesync`, raw DEFLATE/zlib, or RFC 1952 gzip `.chimesync.gz`
    /// written by iOS `CloudSyncManager` so Mac <-> iPhone sync is 100% mutually interoperable.
    private nonisolated static func decodePeerPayload(_ data: Data) -> Data {
        guard let first = data.first else { return data }
        // Plain UTF-8 JSON (starts with `{` or whitespace)
        if first == 0x7B || first == 0x20 || first == 0x0A || first == 0x0D || first == 0x09 {
            return data
        }
        // RFC 1952 gzip header (`0x1f 0x8b`): strip 10-byte header (+ optional FEXTRA/FNAME/FCOMMENT/FHCRC)
        if data.count > 18 && data[0] == 0x1F && data[1] == 0x8B {
            var idx = 10
            let flags = data[3]
            if (flags & 0x04) != 0, idx + 2 <= data.count {
                let xlen = Int(data[idx]) | (Int(data[idx + 1]) << 8)
                idx += 2 + xlen
            }
            if (flags & 0x08) != 0 {
                while idx < data.count && data[idx] != 0 { idx += 1 }
                idx += 1
            }
            if (flags & 0x10) != 0 {
                while idx < data.count && data[idx] != 0 { idx += 1 }
                idx += 1
            }
            if (flags & 0x02) != 0 { idx += 2 }
            if idx < data.count - 8,
               let inflated = inflateBuffer(data.subdata(in: idx..<(data.count - 8)))
            {
                return inflated
            }
        }
        // Raw DEFLATE / Apple `COMPRESSION_ZLIB` stream
        if let inflated = inflateBuffer(data) {
            return inflated
        }
        return data
    }

    private nonisolated static func inflateBuffer(_ compressed: Data) -> Data? {
        guard !compressed.isEmpty else { return nil }
        var dstCapacity = max(compressed.count * 4, 65_536)
        let maxCapacity = 32 * 1024 * 1024
        while dstCapacity <= maxCapacity {
            var dst = Data(count: dstCapacity)
            let decodedSize: Int = compressed.withUnsafeBytes { srcRaw in
                dst.withUnsafeMutableBytes { dstRaw in
                    guard let srcBase = srcRaw.bindMemory(to: UInt8.self).baseAddress,
                          let dstBase = dstRaw.bindMemory(to: UInt8.self).baseAddress
                    else { return 0 }
                    return compression_decode_buffer(
                        dstBase,
                        dstCapacity,
                        srcBase,
                        compressed.count,
                        nil,
                        COMPRESSION_ZLIB
                    )
                }
            }
            if decodedSize == 0 { return nil }
            if decodedSize < dstCapacity {
                dst.count = decodedSize
                return dst
            }
            dstCapacity *= 2
        }
        return nil
    }
}
