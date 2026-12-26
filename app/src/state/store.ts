import { createSignal } from "solid-js";
import * as api from "../api/tauri";
import type { ActiveTab, EngineSettings, EngineStatus, TrebleBoost, VoiceProfile } from "../types";

const [activeTab, setActiveTab] = createSignal<ActiveTab>("listen");
const [status, setStatus] = createSignal<EngineStatus>(api.defaultStatus());
const [voices, setVoices] = createSignal<VoiceProfile[]>([]);
const [announcement, setAnnouncement] = createSignal<string>("");

// Prevent background 4 Hz status ticks from snapping sliders/controls back mid-interaction.
let suppressSettingsSyncUntil = 0;
let settingsFlushTimer: ReturnType<typeof setTimeout> | null = null;
let pendingSettings: EngineSettings | null = null;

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
    console.warn("HearUs refresh error:", err);
  }
}

let unlistenFn: (() => void) | null = null;
let fallbackPollTimer: ReturnType<typeof setInterval> | null = null;
let lastStatusEventMs = 0;

function applyIncomingStatus(next: EngineStatus): void {
  if (Date.now() < suppressSettingsSyncUntil) {
    setStatus((prev) => ({ ...next, settings: prev.settings }));
  } else {
    setStatus(next);
  }
}

export async function initStore(): Promise<void> {
  await refreshAll();
  if (!unlistenFn) {
    try {
      unlistenFn = await api.subscribeStatus((next) => {
        lastStatusEventMs = Date.now();
        applyIncomingStatus(next);
      });
    } catch (err) {
      console.warn("HearUs event subscription failed, using polling fallback:", err);
    }
  }
  if (!fallbackPollTimer && api.isTauriRuntime()) {
    fallbackPollTimer = setInterval(async () => {
      if (Date.now() - lastStatusEventMs < 400) return;
      try {
        applyIncomingStatus(await api.getStatus());
      } catch {
        // Ignore transient IPC errors during app backgrounding.
      }
    }, 150);
  }
}

export function cleanupStore(): void {
  if (settingsFlushTimer) {
    clearTimeout(settingsFlushTimer);
    settingsFlushTimer = null;
  }
  if (fallbackPollTimer) {
    clearInterval(fallbackPollTimer);
    fallbackPollTimer = null;
  }
  if (unlistenFn) {
    unlistenFn();
    unlistenFn = null;
  }
}

export async function toggleListening(): Promise<void> {
  const next = !status().listening;
  setStatus((s) => ({ ...s, listening: next }));
  if (api.isTauriRuntime()) {
    void api.setListening(next);
  }
  announce(next ? "Active listening resumed" : "Listening paused");
}

export async function toggleVoiceSelection(id: string, name: string): Promise<void> {
  let nowSelected = false;
  setStatus((s) => {
    const exists = s.selected_ids.includes(id);
    nowSelected = !exists;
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
  if (api.isTauriRuntime()) {
    void api.toggleVoice(id);
  }
  announce(nowSelected ? `Focused on ${name}` : `Removed ${name} from focus`);
}

export async function selectAllVoices(): Promise<void> {
  setStatus((s) => ({
    ...s,
    selected_ids: [],
    all_voices_mode: true,
    room_voices: s.room_voices.map((v) => ({ ...v, selected: false })),
  }));
  if (api.isTauriRuntime()) {
    void api.selectAllVoices();
  }
  announce("Listening to all voices");
}

export async function clearGuests(): Promise<void> {
  setStatus((s) => ({
    ...s,
    room_voices: s.room_voices.filter((v) => !v.is_guest),
  }));
  if (api.isTauriRuntime()) {
    void api.clearGuests();
  }
  announce("Cleared heard guests");
}

function flushSettings(): void {
  if (!pendingSettings) return;
  const toSend = pendingSettings;
  pendingSettings = null;
  if (api.isTauriRuntime()) {
    void api.updateSettings(toSend);
  }
}

function applySettings(patch: Partial<EngineSettings>, coalesce = false): void {
  const next: EngineSettings = { ...status().settings, ...patch };
  suppressSettingsSyncUntil = Date.now() + 450;
  setStatus((s) => ({ ...s, settings: next }));
  pendingSettings = next;

  if (!coalesce) {
    if (settingsFlushTimer) {
      clearTimeout(settingsFlushTimer);
      settingsFlushTimer = null;
    }
    flushSettings();
    return;
  }

  if (!settingsFlushTimer) {
    settingsFlushTimer = setTimeout(() => {
      settingsFlushTimer = null;
      flushSettings();
    }, 60);
  }
}

export const setIsolationStrength = (strength: number, immediate = false) =>
  applySettings({ isolation_strength: Math.max(0.5, Math.min(1.0, strength)) }, !immediate);

export const setTrebleBoost = (treble_boost: TrebleBoost) =>
  applySettings({ treble_boost }, false);

export const toggleMuteSelf = () =>
  applySettings({ mute_self: !status().settings.mute_self }, false);

export const setPreferBluetoothMic = (prefer_bluetooth_mic: boolean) =>
  applySettings({ prefer_bluetooth_mic }, false);

export async function beginEnrollment(targetProfileId: string | null): Promise<void> {
  setStatus((s) => ({
    ...s,
    enrollment: { ...s.enrollment, active: true, target_profile_id: targetProfileId, speech_sec: 0 },
  }));
  if (api.isTauriRuntime()) {
    void api.startEnrollment(targetProfileId);
  }
}

export async function abortEnrollment(): Promise<void> {
  setStatus((s) => ({ ...s, enrollment: { ...s.enrollment, active: false } }));
  if (api.isTauriRuntime()) {
    void api.cancelEnrollment();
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
    void api.playVoicePreview(id);
  }
  announce("Playing 2-second voice preview");
}

export { activeTab, setActiveTab, status, voices, announcement };
