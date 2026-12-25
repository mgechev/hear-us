use serde::{Deserialize, Serialize};

pub const MODEL_SAMPLE_RATE: u32 = 16_000;
pub const WINDOW_SAMPLES: usize = 25_600; // 1.60 s @ 16 kHz
pub const HOP_SAMPLES: usize = 5_120; // 320 ms @ 16 kHz
pub const STFT_N_FFT: usize = 512;
pub const STFT_HOP: usize = 128;
pub const STFT_BINS: usize = STFT_N_FFT / 2 + 1; // 257
pub const STFT_FRAMES: usize = WINDOW_SAMPLES / STFT_HOP + 1; // 201
pub const SPK_EMB_DIM: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrebleBoost {
    Off,
    Mild,
    Strong,
}

impl Default for TrebleBoost {
    fn default() -> Self {
        Self::Off
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceLiveState {
    Speaking,
    Quiet,
    ListeningFor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceProfile {
    pub id: String,
    pub name: String,
    pub is_self: bool,
    pub avatar_color: String,
    pub created_at: String,
    pub updated_at: String,
    pub enrolled_speech_sec: f32,
    pub quality_score: f32,
    pub embedding_path: String,
    pub prompt_bank_path: String,
    pub enrollment_audio_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoomVoice {
    pub id: String,
    pub name: String,
    pub is_guest: bool,
    pub is_self: bool,
    pub avatar_color: String,
    pub state: VoiceLiveState,
    pub energy: f32,
    pub selected: bool,
    pub last_heard_ms: u64,
    pub speech_sec: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioRouteInfo {
    pub input_name: String,
    pub output_name: String,
    pub headphones_connected: bool,
    pub bluetooth_a2dp: bool,
    pub feedback_detected: bool,
    pub sample_rate_hz: u32,
}

impl Default for AudioRouteInfo {
    fn default() -> Self {
        Self {
            input_name: "Built-in Mic".to_string(),
            output_name: "System Output".to_string(),
            headphones_connected: false,
            bluetooth_a2dp: false,
            feedback_detected: false,
            sample_rate_hz: 48_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineSettings {
    /// 0.50 (Natural 50%) .. 1.00 (Max Focus 100%), default 0.90.
    pub isolation_strength: f32,
    pub treble_boost: TrebleBoost,
    pub mute_self: bool,
    /// Optional iOS/macOS HFP override (off by default to protect A2DP quality).
    pub prefer_bluetooth_mic: bool,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            isolation_strength: 0.90,
            treble_boost: TrebleBoost::Off,
            mute_self: false,
            prefer_bluetooth_mic: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrollmentStatus {
    pub active: bool,
    pub target_profile_id: Option<String>,
    pub speech_sec: f32,
    pub total_sec: f32,
    pub snr_db: f32,
    pub noisy_room: bool,
    pub level: f32,
    pub waveform: Vec<f32>,
}

impl Default for EnrollmentStatus {
    fn default() -> Self {
        Self {
            active: false,
            target_profile_id: None,
            speech_sec: 0.0,
            total_sec: 0.0,
            snr_db: 20.0,
            noisy_room: false,
            level: 0.0,
            waveform: vec![0.0; 24],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatus {
    pub listening: bool,
    pub model_loaded: bool,
    pub model_name: String,
    pub rtf: f32,
    pub latency_ms: f32,
    pub sink_attached: bool,
    pub route: AudioRouteInfo,
    pub settings: EngineSettings,
    pub all_voices_mode: bool,
    pub selected_ids: Vec<String>,
    pub room_voices: Vec<RoomVoice>,
    pub enrollment: EnrollmentStatus,
    pub input_level: f32,
}

/// Metadata delivered alongside each isolated 16 kHz PCM chunk to `IsolatedAudioSink`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkMeta {
    pub selected_speaker_ids: Vec<String>,
    pub active_speaker_labels: Vec<String>,
    pub timestamp_ms: u64,
    pub sample_rate: u32,
}
