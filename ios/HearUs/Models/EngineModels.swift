import Foundation

enum TrebleBoost: String, Codable, CaseIterable, Identifiable {
    case off
    case mild
    case strong

    var id: String { rawValue }

    var label: String {
        switch self {
        case .off: return "Off"
        case .mild: return "Mild"
        case .strong: return "Strong"
        }
    }
}

enum VoiceLiveState: String, Codable {
    case speaking
    case quiet
    case listeningFor = "listening_for"

    var label: String {
        switch self {
        case .speaking: return "Speaking"
        case .quiet: return "Quiet"
        case .listeningFor: return "Listening"
        }
    }
}

struct VoiceProfile: Codable, Identifiable, Equatable {
    let id: String
    let name: String
    let isSelf: Bool
    let avatarColor: String
    let createdAt: String
    let updatedAt: String
    let enrolledSpeechSec: Float
    let qualityScore: Float
    let embeddingPath: String
    let promptBankPath: String
    let enrollmentAudioPath: String

    enum CodingKeys: String, CodingKey {
        case id, name
        case isSelf = "is_self"
        case avatarColor = "avatar_color"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
        case enrolledSpeechSec = "enrolled_speech_sec"
        case qualityScore = "quality_score"
        case embeddingPath = "embedding_path"
        case promptBankPath = "prompt_bank_path"
        case enrollmentAudioPath = "enrollment_audio_path"
    }
}

struct RoomVoice: Codable, Identifiable, Equatable {
    let id: String
    let name: String
    let isGuest: Bool
    let isSelf: Bool
    let avatarColor: String
    let state: VoiceLiveState
    let energy: Float
    var selected: Bool
    let lastHeardMs: UInt64
    let speechSec: Float

    enum CodingKeys: String, CodingKey {
        case id, name, state, energy, selected
        case isGuest = "is_guest"
        case isSelf = "is_self"
        case avatarColor = "avatar_color"
        case lastHeardMs = "last_heard_ms"
        case speechSec = "speech_sec"
    }
}

struct AudioRouteInfo: Codable, Equatable {
    let inputName: String
    let outputName: String
    let headphonesConnected: Bool
    let bluetoothA2dp: Bool
    let feedbackDetected: Bool
    let sampleRateHz: UInt32

    enum CodingKeys: String, CodingKey {
        case inputName = "input_name"
        case outputName = "output_name"
        case headphonesConnected = "headphones_connected"
        case bluetoothA2dp = "bluetooth_a2dp"
        case feedbackDetected = "feedback_detected"
        case sampleRateHz = "sample_rate_hz"
    }

    static let initial = AudioRouteInfo(
        inputName: "iPhone Mic",
        outputName: "iPhone Speaker",
        headphonesConnected: false,
        bluetoothA2dp: false,
        feedbackDetected: false,
        sampleRateHz: 48_000
    )
}

struct EngineSettings: Codable, Equatable {
    var isolationStrength: Float
    var trebleBoost: TrebleBoost
    var muteSelf: Bool
    var preferBluetoothMic: Bool

    enum CodingKeys: String, CodingKey {
        case isolationStrength = "isolation_strength"
        case trebleBoost = "treble_boost"
        case muteSelf = "mute_self"
        case preferBluetoothMic = "prefer_bluetooth_mic"
    }

    static let initial = EngineSettings(
        isolationStrength: 0.90,
        trebleBoost: .off,
        muteSelf: false,
        preferBluetoothMic: false
    )
}

struct EnrollmentStatus: Codable, Equatable {
    var active: Bool
    var targetProfileId: String?
    var speechSec: Float
    var totalSec: Float
    var snrDb: Float
    var noisyRoom: Bool
    var level: Float
    var waveform: [Float]

    enum CodingKeys: String, CodingKey {
        case active, level, waveform
        case targetProfileId = "target_profile_id"
        case speechSec = "speech_sec"
        case totalSec = "total_sec"
        case snrDb = "snr_db"
        case noisyRoom = "noisy_room"
    }

    static let initial = EnrollmentStatus(
        active: false,
        targetProfileId: nil,
        speechSec: 0,
        totalSec: 0,
        snrDb: 20,
        noisyRoom: false,
        level: 0,
        waveform: Array(repeating: 0.08, count: 24)
    )
}

struct EngineStatus: Codable, Equatable {
    var listening: Bool
    var modelLoaded: Bool
    var modelName: String
    var rtf: Float
    var latencyMs: Float
    var sinkAttached: Bool
    var route: AudioRouteInfo
    var settings: EngineSettings
    var allVoicesMode: Bool
    var selectedIds: [String]
    var roomVoices: [RoomVoice]
    var enrollment: EnrollmentStatus
    var inputLevel: Float

    enum CodingKeys: String, CodingKey {
        case listening, rtf, route, settings, enrollment
        case modelLoaded = "model_loaded"
        case modelName = "model_name"
        case latencyMs = "latency_ms"
        case sinkAttached = "sink_attached"
        case allVoicesMode = "all_voices_mode"
        case selectedIds = "selected_ids"
        case roomVoices = "room_voices"
        case inputLevel = "input_level"
    }

    static let initial = EngineStatus(
        listening: true,
        modelLoaded: false,
        modelName: "Loading CoreML ANE…",
        rtf: 0,
        latencyMs: 0,
        sinkAttached: false,
        route: .initial,
        settings: .initial,
        allVoicesMode: true,
        selectedIds: [],
        roomVoices: [],
        enrollment: .initial,
        inputLevel: 0
    )
}
