export type TrebleBoost = "off" | "mild" | "strong";

export type VoiceLiveState = "speaking" | "quiet" | "listening_for";

export interface VoiceProfile {
  id: string;
  name: string;
  is_self: boolean;
  avatar_color: string;
  created_at: string;
  updated_at: string;
  enrolled_speech_sec: number;
  quality_score: number;
  embedding_path: string;
  prompt_bank_path: string;
  enrollment_audio_path: string;
}

export interface RoomVoice {
  id: string;
  name: string;
  is_guest: boolean;
  is_self: boolean;
  avatar_color: string;
  state: VoiceLiveState;
  energy: number;
  selected: boolean;
  last_heard_ms: number;
  speech_sec: number;
}

export interface AudioRouteInfo {
  input_name: string;
  output_name: string;
  headphones_connected: boolean;
  bluetooth_a2dp: boolean;
  feedback_detected: boolean;
  sample_rate_hz: number;
}

export interface EngineSettings {
  isolation_strength: number;
  treble_boost: TrebleBoost;
  mute_self: boolean;
  prefer_bluetooth_mic: boolean;
}

export interface EnrollmentStatus {
  active: boolean;
  target_profile_id: string | null;
  speech_sec: number;
  total_sec: number;
  snr_db: number;
  noisy_room: boolean;
  level: number;
  waveform: number[];
}

export interface EngineStatus {
  listening: boolean;
  model_loaded: boolean;
  model_name: string;
  rtf: number;
  latency_ms: number;
  sink_attached: boolean;
  route: AudioRouteInfo;
  settings: EngineSettings;
  all_voices_mode: boolean;
  selected_ids: string[];
  room_voices: RoomVoice[];
  enrollment: EnrollmentStatus;
  input_level: number;
}

export type ActiveTab = "listen" | "voices";
