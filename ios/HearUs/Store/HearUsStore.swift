import Foundation
import Observation

@MainActor
@Observable
final class HearUsStore {
    var status: EngineStatus = .initial
    var voices: [VoiceProfile] = []
    var isStarted = false

    private let engine = HearUsEngine.shared
    private var pollTask: Task<Void, Never>?
    private var suppressSettingsSyncUntil: Date = .distantPast

    func start() {
        guard !isStarted else { return }
        isStarted = true
        Task.detached(priority: .userInitiated) { [engine] in
            engine.start()
            await MainActor.run { [weak self] in
                self?.refreshImmediate()
                self?.startPolling()
            }
        }
    }

    func stopPolling() {
        pollTask?.cancel()
        pollTask = nil
    }

    func refreshImmediate() {
        if let next = engine.fetchStatus() {
            applyStatus(next)
        }
        voices = engine.listVoices()
    }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let enrolling = self.status.enrollment.active
                if let next = self.engine.fetchStatus() {
                    self.applyStatus(next)
                }
                let delayMs: UInt64 = enrolling ? 55 : 120
                try? await Task.sleep(for: .milliseconds(delayMs))
            }
        }
    }

    private func applyStatus(_ next: EngineStatus) {
        if Date() < suppressSettingsSyncUntil {
            var merged = next
            merged.settings = status.settings
            status = merged
        } else {
            status = next
        }
    }

    // MARK: - Listening & Focus

    func toggleListening() {
        let next = !status.listening
        status.listening = next
        engine.setListening(next)
    }

    func toggleVoice(id: String) {
        if let idx = status.selectedIds.firstIndex(of: id) {
            status.selectedIds.remove(at: idx)
        } else {
            status.selectedIds.append(id)
            status.selectedIds.sort()
        }
        status.allVoicesMode = status.selectedIds.isEmpty
        for i in status.roomVoices.indices {
            status.roomVoices[i].selected = status.selectedIds.contains(status.roomVoices[i].id)
        }
        engine.toggleVoice(id: id)
    }

    func selectAllVoices() {
        status.selectedIds.removeAll()
        status.allVoicesMode = true
        for i in status.roomVoices.indices {
            status.roomVoices[i].selected = false
        }
        engine.selectAllVoices()
    }

    func clearGuests() {
        status.roomVoices.removeAll { $0.isGuest }
        engine.clearGuests()
    }

    // MARK: - Settings

    func updateIsolationStrength(_ value: Float) {
        var next = status.settings
        next.isolationStrength = min(1.0, max(0.5, value))
        applySettingsOptimistically(next)
    }

    func updateTrebleBoost(_ boost: TrebleBoost) {
        var next = status.settings
        next.trebleBoost = boost
        applySettingsOptimistically(next)
    }

    func updateMuteSelf(_ muted: Bool) {
        var next = status.settings
        next.muteSelf = muted
        applySettingsOptimistically(next)
    }

    func updatePreferBluetoothMic(_ prefer: Bool) {
        var next = status.settings
        next.preferBluetoothMic = prefer
        applySettingsOptimistically(next)
    }

    private func applySettingsOptimistically(_ next: EngineSettings) {
        suppressSettingsSyncUntil = Date().addingTimeInterval(0.45)
        status.settings = next
        engine.updateSettings(next)
    }

    // MARK: - Enrollment & Voicebook

    func beginEnrollment(targetProfileId: String? = nil) {
        status.enrollment.active = true
        status.enrollment.targetProfileId = targetProfileId
        status.enrollment.speechSec = 0
        engine.startEnrollment(targetProfileId: targetProfileId)
    }

    func cancelEnrollment() {
        status.enrollment.active = false
        engine.cancelEnrollment()
    }

    func finishEnrollment(name: String, isSelf: Bool, append: Bool) async -> Bool {
        let saved: VoiceProfile? = await Task.detached(priority: .userInitiated) { [engine] in
            engine.finishEnrollment(name: name, isSelf: isSelf, append: append)
        }.value
        refreshImmediate()
        return saved != nil
    }

    func saveGuest(guestId: String, name: String, isSelf: Bool) async -> Bool {
        let saved: VoiceProfile? = await Task.detached(priority: .userInitiated) { [engine] in
            engine.saveGuest(guestId: guestId, name: name, isSelf: isSelf)
        }.value
        refreshImmediate()
        return saved != nil
    }

    func renameVoice(id: String, name: String) async {
        _ = await Task.detached(priority: .userInitiated) { [engine] in
            engine.renameVoice(id: id, name: name)
        }.value
        refreshImmediate()
    }

    func setSelfVoice(id: String, isSelf: Bool) async {
        _ = await Task.detached(priority: .userInitiated) { [engine] in
            engine.setSelfVoice(id: id, isSelf: isSelf)
        }.value
        refreshImmediate()
    }

    func deleteVoice(id: String) async {
        await Task.detached(priority: .userInitiated) { [engine] in
            engine.deleteVoice(id: id)
        }.value
        refreshImmediate()
    }

    func playPreview(id: String) {
        engine.playPreview(id: id)
    }
}
