import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type { EngineSettings, EngineStatus, VoiceProfile } from "../types";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export const defaultStatus = (): EngineStatus => ({
  listening: true,
  model_loaded: true,
  model_name: "VoiceLock-PIT-Pro INT8 + CAM++",
  rtf: 0.24,
  latency_ms: 78.0,
  sink_attached: false,
  route: {
    input_name: "Built-in Mic",
    output_name: "AirPods Pro",
    headphones_connected: true,
    bluetooth_a2dp: true,
    feedback_detected: false,
    sample_rate_hz: 48_000,
  },
  settings: {
    isolation_strength: 0.9,
    treble_boost: "off",
    mute_self: false,
    prefer_bluetooth_mic: false,
  },
  all_voices_mode: true,
  selected_ids: [],
  room_voices: [],
  enrollment: {
    active: false,
    target_profile_id: null,
    speech_sec: 0,
    total_sec: 0,
    snr_db: 18,
    noisy_room: false,
    level: 0,
    waveform: Array.from({ length: 24 }, () => 0.08),
  },
  input_level: 0.08,
});

export async function getStatus(): Promise<EngineStatus> {
  if (!isTauriRuntime()) return defaultStatus();
  return invoke<EngineStatus>("get_status");
}

export async function setListening(listening: boolean): Promise<EngineStatus> {
  if (!isTauriRuntime()) return { ...defaultStatus(), listening };
  return invoke<EngineStatus>("set_listening", { listening });
}

export async function toggleVoice(id: string): Promise<EngineStatus> {
  return invoke<EngineStatus>("toggle_voice", { id });
}

export async function selectAllVoices(): Promise<EngineStatus> {
  return invoke<EngineStatus>("select_all_voices");
}

export async function clearGuests(): Promise<EngineStatus> {
  return invoke<EngineStatus>("clear_guests");
}

export async function updateSettings(settings: EngineSettings): Promise<EngineStatus> {
  return invoke<EngineStatus>("update_settings", { settings });
}

export async function listVoices(): Promise<VoiceProfile[]> {
  if (!isTauriRuntime()) return [];
  return invoke<VoiceProfile[]>("list_voices");
}

export async function startEnrollment(targetProfileId: string | null): Promise<EngineStatus> {
  return invoke<EngineStatus>("start_enrollment", { targetProfileId });
}

export async function cancelEnrollment(): Promise<EngineStatus> {
  return invoke<EngineStatus>("cancel_enrollment");
}

export async function finishEnrollment(
  name: string,
  isSelf: boolean,
  append: boolean,
): Promise<VoiceProfile> {
  return invoke<VoiceProfile>("finish_enrollment", { name, isSelf, append });
}

export async function saveGuestAsVoice(
  guestId: string,
  name: string,
  isSelf: boolean,
): Promise<VoiceProfile> {
  return invoke<VoiceProfile>("save_guest_as_voice", { guestId, name, isSelf });
}

export async function renameVoice(id: string, name: string): Promise<VoiceProfile> {
  return invoke<VoiceProfile>("rename_voice", { id, name });
}

export async function setSelfVoice(id: string, isSelf: boolean): Promise<VoiceProfile> {
  return invoke<VoiceProfile>("set_self_voice", { id, isSelf });
}

export async function deleteVoice(id: string): Promise<void> {
  return invoke<void>("delete_voice", { id });
}

export async function playVoicePreview(id: string): Promise<void> {
  return invoke<void>("play_voice_preview", { id });
}

export async function subscribeStatus(
  onStatus: (status: EngineStatus) => void,
): Promise<UnlistenFn> {
  if (!isTauriRuntime()) {
    return () => {};
  }
  return listen<EngineStatus>("voicelock://status", (event) => {
    onStatus(event.payload);
  });
}
