import Foundation

/// Safe Swift wrapper over the Rust C FFI (`libvoicelock_lib.a`).
final class HearUsEngine: Sendable {
    static let shared = HearUsEngine()

    private let decoder = JSONDecoder()
    private let encoder = JSONEncoder()

    private init() {}

    func start() {
        let appSupport = FileManager.default
            .urls(for: .applicationSupportDirectory, in: .userDomainMask)
            .first ?? URL(fileURLWithPath: NSTemporaryDirectory())
        let dataDir = appSupport.appendingPathComponent("HearUs", isDirectory: true)
        try? FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        let resourceDir = Bundle.main.resourcePath ?? ""

        dataDir.path.withCString { dataPtr in
            resourceDir.withCString { resPtr in
                _ = hearus_init(dataPtr, resPtr)
            }
        }
    }

    func fetchStatus() -> EngineStatus? {
        decodeOwned(hearus_get_status_json(), as: EngineStatus.self)
    }

    func listVoices() -> [VoiceProfile] {
        decodeOwned(hearus_list_voices_json(), as: [VoiceProfile].self) ?? []
    }

    func setListening(_ enabled: Bool) {
        _ = hearus_set_listening(enabled)
    }

    func toggleVoice(id: String) {
        id.withCString { _ = hearus_toggle_voice($0) }
    }

    func selectAllVoices() {
        _ = hearus_select_all_voices()
    }

    func clearGuests() {
        _ = hearus_clear_guests()
    }

    func updateSettings(_ settings: EngineSettings) {
        guard let data = try? encoder.encode(settings),
              let json = String(data: data, encoding: .utf8)
        else { return }
        json.withCString { _ = hearus_update_settings_json($0) }
    }

    func startEnrollment(targetProfileId: String?) {
        if let targetProfileId {
            targetProfileId.withCString { _ = hearus_start_enrollment($0) }
        } else {
            _ = hearus_start_enrollment(nil)
        }
    }

    func cancelEnrollment() {
        _ = hearus_cancel_enrollment()
    }

    func finishEnrollment(name: String, isSelf: Bool, append: Bool) -> VoiceProfile? {
        name.withCString { ptr in
            decodeOwned(hearus_finish_enrollment_json(ptr, isSelf, append), as: VoiceProfile.self)
        }
    }

    func saveGuest(guestId: String, name: String, isSelf: Bool) -> VoiceProfile? {
        guestId.withCString { gPtr in
            name.withCString { nPtr in
                decodeOwned(hearus_save_guest_json(gPtr, nPtr, isSelf), as: VoiceProfile.self)
            }
        }
    }

    func renameVoice(id: String, name: String) -> VoiceProfile? {
        id.withCString { idPtr in
            name.withCString { namePtr in
                decodeOwned(hearus_rename_voice_json(idPtr, namePtr), as: VoiceProfile.self)
            }
        }
    }

    func setSelfVoice(id: String, isSelf: Bool) -> VoiceProfile? {
        id.withCString { idPtr in
            decodeOwned(hearus_set_self_voice_json(idPtr, isSelf), as: VoiceProfile.self)
        }
    }

    func deleteVoice(id: String) {
        id.withCString { _ = hearus_delete_voice($0) }
    }

    func playPreview(id: String) {
        id.withCString { _ = hearus_play_voice_preview($0) }
    }

    private func decodeOwned<T: Decodable>(_ rawPtr: UnsafeMutablePointer<CChar>?, as type: T.Type) -> T? {
        guard let rawPtr else { return nil }
        defer { hearus_free_string(rawPtr) }
        let jsonStr = String(cString: rawPtr)
        guard let data = jsonStr.data(using: .utf8) else { return nil }
        return try? decoder.decode(type, from: data)
    }
}
