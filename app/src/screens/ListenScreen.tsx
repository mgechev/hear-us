import { For, Show, createMemo, createSignal } from "solid-js";
import { AudioRoutePill } from "../components/AudioRoutePill";
import { SaveGuestDialog, SettingsDialog } from "../components/Dialogs";
import { VoiceCard } from "../components/VoiceCard";
import {
  clearGuests,
  promoteGuest,
  selectAllVoices,
  setIsolationStrength,
  setPreferBluetoothMic,
  setTrebleBoost,
  status,
  toggleListening,
  toggleMuteSelf,
  toggleVoiceSelection,
} from "../state/store";
import type { RoomVoice, TrebleBoost } from "../types";

export function ListenScreen() {
  const [controlsOpen, setControlsOpen] = createSignal(true);
  const [settingsOpen, setSettingsOpen] = createSignal(false);
  const [guestToSave, setGuestToSave] = createSignal<RoomVoice | null>(null);

  const hasSelfVoice = createMemo(() => status().room_voices.some((v) => v.is_self));
  const hasGuests = createMemo(() => status().room_voices.some((v) => v.is_guest));

  const activeOrSelected = createMemo(() =>
    status().room_voices.filter((v) => v.state === "speaking" || v.selected),
  );
  const quietVoices = createMemo(() =>
    status().room_voices.filter((v) => v.state === "quiet" && !v.selected),
  );
  const waitingFamiliar = createMemo(() =>
    status().room_voices.filter((v) => v.state === "listening_for" && !v.selected),
  );

  const strengthPct = () => Math.round(status().settings.isolation_strength * 100);

  return (
    <section aria-label="Active listening">
      <div class="status-bar">
        <div class="live-indicator">
          <span class={`live-dot ${status().listening ? "" : "paused"}`} aria-hidden="true" />
          <span>{status().listening ? "Active Listening" : "Paused"}</span>
        </div>

        <button
          type="button"
          class={`btn ${status().listening ? "" : "btn-primary"}`}
          aria-pressed={!status().listening ? "true" : "false"}
          onClick={() => void toggleListening()}
        >
          {status().listening ? "Pause" : "Resume"}
        </button>
      </div>

      <AudioRoutePill route={status().route} />

      <div class="quick-actions" role="group" aria-label="Voice selection shortcuts">
        <button
          type="button"
          class="btn btn-pill"
          aria-pressed={status().all_voices_mode ? "true" : "false"}
          onClick={() => void selectAllVoices()}
        >
          All Voices
        </button>

        <Show when={hasSelfVoice()}>
          <button
            type="button"
            class="btn btn-pill"
            aria-pressed={status().settings.mute_self ? "true" : "false"}
            onClick={() => void toggleMuteSelf()}
          >
            Mute My Voice
          </button>
        </Show>

        <Show when={hasGuests()}>
          <button type="button" class="btn btn-pill" onClick={() => void clearGuests()}>
            Clear Guests
          </button>
        </Show>
      </div>

      <Show
        when={status().room_voices.length > 0}
        fallback={
          <div class="empty-state">
            <p style={{ margin: "0 0 8px", "font-weight": "700", color: "var(--text-primary)" }}>
              Listening to the room…
            </p>
            <p style={{ margin: 0 }}>
              Anyone who speaks will appear here as Guest 1, Guest 2, etc., or teach familiar people in the Voices tab.
            </p>
          </div>
        }
      >
        <Show when={activeOrSelected().length > 0}>
          <h2 class="section-heading">Speaking &amp; Selected</h2>
          <ul class="voice-grid" role="list">
            <For each={activeOrSelected()}>
              {(voice) => (
                <VoiceCard
                  voice={voice}
                  onToggle={(v) => void toggleVoiceSelection(v.id, v.name)}
                  onSaveGuest={(v) => setGuestToSave(v)}
                />
              )}
            </For>
          </ul>
        </Show>

        <Show when={quietVoices().length > 0}>
          <h2 class="section-heading">Recently Heard (Quiet)</h2>
          <ul class="voice-grid" role="list">
            <For each={quietVoices()}>
              {(voice) => (
                <VoiceCard
                  voice={voice}
                  onToggle={(v) => void toggleVoiceSelection(v.id, v.name)}
                  onSaveGuest={(v) => setGuestToSave(v)}
                />
              )}
            </For>
          </ul>
        </Show>

        <Show when={waitingFamiliar().length > 0}>
          <h2 class="section-heading">Saved Voices — Tap to Pre-Select</h2>
          <ul class="voice-grid" role="list">
            <For each={waitingFamiliar()}>
              {(voice) => (
                <VoiceCard
                  voice={voice}
                  onToggle={(v) => void toggleVoiceSelection(v.id, v.name)}
                  onSaveGuest={(v) => setGuestToSave(v)}
                />
              )}
            </For>
          </ul>
        </Show>
      </Show>

      <div class="control-strip">
        <div class="control-strip-header">
          <button
            type="button"
            class="btn"
            aria-expanded={controlsOpen() ? "true" : "false"}
            onClick={() => setControlsOpen((v) => !v)}
          >
            <span>Sound Controls</span>
            <span aria-hidden="true">{controlsOpen() ? "▾" : "▸"}</span>
          </button>

          <button
            type="button"
            class="btn"
            aria-label="Audio and model settings"
            onClick={() => setSettingsOpen(true)}
          >
            <span aria-hidden="true">⚙</span>
            <span>Settings</span>
          </button>
        </div>

        <Show when={controlsOpen()}>
          <div class="control-strip-body">
            <div class="slider-row">
              <div class="slider-label-row">
                <label for="isolation-strength-slider">Isolation Strength</label>
                <span>{strengthPct()}%</span>
              </div>
              <input
                id="isolation-strength-slider"
                type="range"
                min="50"
                max="100"
                step="5"
                value={strengthPct()}
                onInput={(e) => void setIsolationStrength(Number(e.currentTarget.value) / 100)}
              />
              <div
                style={{
                  display: "flex",
                  "justify-content": "space-between",
                  "font-size": "0.85rem",
                  color: "var(--text-muted)",
                }}
              >
                <span>Natural 50%</span>
                <span>Max Focus 100%</span>
              </div>
            </div>

            <div>
              <div style={{ "font-weight": "600", "margin-bottom": "8px" }}>
                Clarity / Treble Boost (2–6 kHz)
              </div>
              <div class="segmented-row" role="group" aria-label="Clarity treble boost">
                {(["off", "mild", "strong"] as TrebleBoost[]).map((level) => (
                  <button
                    type="button"
                    class="btn btn-pill"
                    aria-pressed={status().settings.treble_boost === level ? "true" : "false"}
                    onClick={() => void setTrebleBoost(level)}
                  >
                    {level === "off" ? "Off" : level === "mild" ? "Mild" : "Strong"}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </Show>
      </div>

      <SaveGuestDialog
        guest={guestToSave()}
        onConfirm={promoteGuest}
        onClose={() => setGuestToSave(null)}
      />

      <SettingsDialog
        open={settingsOpen()}
        status={status()}
        onToggleBluetoothMic={setPreferBluetoothMic}
        onClose={() => setSettingsOpen(false)}
      />
    </section>
  );
}
