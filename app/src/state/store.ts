import { createSignal } from "solid-js";
import * as api from "../api/tauri";
import type { ActiveTab, EngineSettings, EngineStatus, TrebleBoost, VoiceProfile } from "../types";

const [activeTab, setActiveTab] = createSignal<ActiveTab>("listen");
const [status, setStatus] = createSignal<EngineStatus>(api.defaultStatus());
const [voices, setVoices] = createSignal<VoiceProfile[]>([]);
const [announcement, setAnnouncement] = createSignal<string>("");

function announce(message: string): void {
  setAnnouncement("");
  queueMicrotask(() => setAnnouncement(message));
}

async function refreshAll(): Promise<void> {
  try {
    const [st, list] = await Promise.all([api.getStatus(), api.listVoices()]);
    setStatus(st);
    setVoices(list);
  } catch (err) {
    console.warn("VoiceLock refresh error:", err);
  }
}

let unlistenFn: (() => void) | null = null;

export async function initStore(): Promise<void> {
  await refreshAll();
  if (!unlistenFn) {
    unlistenFn = await api.subscribeStatus((next) => setStatus(next));
  }
}

export function cleanupStore(): void {
  if (unlistenFn) {
    unlistenFn();
    unlistenFn = null;
  }
}

export async function toggleListening(): Promise<void> {
  const next = !status().listening;
  if (api.isTauriRuntime()) {
    setStatus(await api.setListening(next));
  } else {
    setStatus((s) => ({ ...s, listening: next }));
  }
  announce(next ? "Active listening resumed" : "Listening paused");
}

export async function toggleVoiceSelection(id: string, name: string): Promise<void> {
  if (api.isTauriRuntime()) {
    setStatus(await api.toggleVoice(id));
  } else {
    setStatus((s) => {
      const exists = s.selected_ids.includes(id);
      const selected_ids = exists
        ? s.selected_ids.filter((x) => x !== id)
        : [...s.selected_ids, id];
      return {
        ...s,
        selected_ids,
        all_voices_mode: selected_ids.length === 0,
        room_voices: s.room_voices.map((v) => ({ ...v, selected: selected_ids.includes(v.id) })),
      };
    });
  }
  const nowSelected = status().selected_ids.includes(id);
  announce(nowSelected ? `Focused on ${name}` : `Removed ${name} from focus`);
}

export async function selectAllVoices(): Promise<void> {
  if (api.isTauriRuntime()) {
    setStatus(await api.selectAllVoices());
  } else {
    setStatus((s) => ({
      ...s,
      selected_ids: [],
      all_voices_mode: true,
      room_voices: s.room_voices.map((v) => ({ ...v, selected: false })),
    }));
  }
  announce("Listening to all voices");
}

export async function clearGuests(): Promise<void> {
  if (api.isTauriRuntime()) {
    setStatus(await api.clearGuests());
  } else {
    setStatus((s) => ({
      ...s,
      room_voices: s.room_voices.filter((v) => !v.is_guest),
    }));
  }
  announce("Cleared heard guests");
}

async function applySettings(patch: Partial<EngineSettings>): Promise<void> {
  const next: EngineSettings = { ...status().settings, ...patch };
  if (api.isTauriRuntime()) {
    setStatus(await api.updateSettings(next));
  } else {
    setStatus((s) => ({ ...s, settings: next }));
  }
}

export const setIsolationStrength = (strength: number) =>
  applySettings({ isolation_strength: Math.max(0.5, Math.min(1.0, strength)) });

export const setTrebleBoost = (treble_boost: TrebleBoost) =>
  applySettings({ treble_boost });

export const toggleMuteSelf = () =>
  applySettings({ mute_self: !status().settings.mute_self });

export const setPreferBluetoothMic = (prefer_bluetooth_mic: boolean) =>
  applySettings({ prefer_bluetooth_mic });

export async function beginEnrollment(targetProfileId: string | null): Promise<void> {
  if (api.isTauriRuntime()) {
    setStatus(await api.startEnrollment(targetProfileId));
  } else {
    setStatus((s) => ({
      ...s,
      enrollment: { ...s.enrollment, active: true, target_profile_id: targetProfileId, speech_sec: 5.2 },
    }));
  }
}

export async function abortEnrollment(): Promise<void> {
  if (api.isTauriRuntime()) {
    setStatus(await api.cancelEnrollment());
  } else {
    setStatus((s) => ({ ...s, enrollment: { ...s.enrollment, active: false } }));
  }
}

export async function saveEnrollment(name: string, isSelf: boolean, append: boolean): Promise<void> {
  if (api.isTauriRuntime()) {
    await api.finishEnrollment(name, isSelf, append);
    await refreshAll();
  }
  announce(`Saved voice profile for ${name}`);
}

export async function promoteGuest(guestId: string, name: string, isSelf: boolean): Promise<void> {
  if (api.isTauriRuntime()) {
    await api.saveGuestAsVoice(guestId, name, isSelf);
    await refreshAll();
  }
  announce(`Saved guest as ${name}`);
}

export async function renameSavedVoice(id: string, name: string): Promise<void> {
  if (api.isTauriRuntime()) {
    await api.renameVoice(id, name);
    await refreshAll();
  }
  announce(`Renamed voice to ${name}`);
}

export async function toggleSelfVoice(id: string, isSelf: boolean): Promise<void> {
  if (api.isTauriRuntime()) {
    await api.setSelfVoice(id, isSelf);
    await refreshAll();
  }
  announce(isSelf ? "Marked as My Voice" : "Removed My Voice tag");
}

export async function removeSavedVoice(id: string, name: string): Promise<void> {
  if (api.isTauriRuntime()) {
    await api.deleteVoice(id);
    await refreshAll();
  }
  announce(`Deleted voice profile ${name}`);
}

export async function previewSavedVoice(id: string): Promise<void> {
  if (api.isTauriRuntime()) {
    await api.playVoicePreview(id);
  }
  announce("Playing 2-second voice preview");
}

export { activeTab, setActiveTab, status, voices, announcement };
