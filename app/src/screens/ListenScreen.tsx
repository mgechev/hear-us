import { For, Show, createMemo, createSignal } from "solid-js";
import { SaveGuestDialog } from "../components/Dialogs";
import { AlertIcon, HeadphonesIcon, PauseIcon, PlayIcon, SpeakerIcon } from "../components/Icons";
import { VoiceCard } from "../components/VoiceCard";
import {
  clearGuests,
  promoteGuest,
  selectAllVoices,
  setIsolationStrength,
  setTrebleBoost,
  status,
  toggleListening,
  toggleMuteSelf,
  toggleVoiceSelection,
} from "../state/store";
import type { RoomVoice, TrebleBoost } from "../types";

const METER_WEIGHTS = [0.45, 0.72, 1.0, 0.88, 0.62, 0.94, 0.78, 0.52];

export function ListenScreen() {
  const [guestToSave, setGuestToSave] = createSignal<RoomVoice | null>(null);

  const hasSelfVoice = createMemo(() => status().room_voices.some((v) => v.is_self));
  const hasGuests = createMemo(() => status().room_voices.some((v) => v.is_guest));

  const strengthPct = () => Math.round(status().settings.isolation_strength * 100);
  const sliderFillPct = () => `${((strengthPct() - 50) / 50) * 100}%`;

  const route = () => status().route;

  return (
    <div class="main-scroll">
      {/* Hero Transport & Audio Route Inset Card */}
      <section class="ios-section" aria-label="Listening status">
        <div class="ios-card">
          <div class="hero-top-row">
            <div class="hero-status-left">
              <span class={`live-led ${status().listening ? "" : "paused"}`} aria-hidden="true" />
              <div class="hero-status-text">
                <span class="hero-title">
                  {status().listening ? "Listening" : "Paused"}
                </span>
                <div
                  class={`mini-meter ${status().listening ? "" : "paused"}`}
                  aria-label={`Mic level ${Math.round(status().input_level * 100)} percent`}
                >
                  <For each={METER_WEIGHTS}>
                    {(w) => (
                      <span
                        class="mini-meter-bar"
                        style={{
                          height: `${
                            status().listening
                              ? Math.max(3, Math.round(status().input_level * w * 14))
                              : 3
                          }px`,
                        }}
                      />
                    )}
                  </For>
                </div>
              </div>
            </div>

            <button
              type="button"
              class={`ios-capsule-btn ${status().listening ? "" : "primary"}`}
              aria-pressed={!status().listening ? "true" : "false"}
              onClick={() => void toggleListening()}
            >
              <Show when={status().listening} fallback={<PlayIcon />}>
                <PauseIcon />
              </Show>
              <span>{status().listening ? "Pause" : "Resume"}</span>
            </button>
          </div>

          <div class="ios-divider" />

          <div class="hero-route-row">
            <div class="hero-route-left">
              <Show when={route().headphones_connected} fallback={<SpeakerIcon />}>
                <HeadphonesIcon />
              </Show>
              <span class="hero-route-name">
                {route().input_name} → {route().output_name}
              </span>
            </div>
            <span class="hero-latency-tag mono-tabular">
              {status().latency_ms > 0 ? `${status().latency_ms.toFixed(0)} ms` : "Ready"}
            </span>
          </div>

          <Show when={route().feedback_detected}>
            <div role="alert" class="ios-inline-alert danger">
              <AlertIcon />
              <span>Feedback detected — output muted. Connect AirPods or wired headphones.</span>
            </div>
          </Show>

          <Show when={!route().headphones_connected && !route().feedback_detected}>
            <div role="status" class="ios-inline-alert">
              <HeadphonesIcon />
              <span>Connect AirPods or wired headphones to hear isolated voices without echo.</span>
            </div>
          </Show>
        </div>
      </section>

      {/* Voices in the Room (iOS Inset Grouped List) */}
      <section class="ios-section" aria-label="Voices in the room">
        <div class="ios-section-header">
          <h2 class="ios-section-title">Voices in the Room</h2>
          <Show when={hasGuests()}>
            <button type="button" class="ios-text-action" onClick={() => void clearGuests()}>
              Clear Guests
            </button>
          </Show>
        </div>

        <div class="ios-segmented" role="group" aria-label="Focus mode">
          <button
            type="button"
            class="ios-seg-btn"
            aria-pressed={status().all_voices_mode ? "true" : "false"}
            onClick={() => void selectAllVoices()}
          >
            All Voices
          </button>
          <Show when={hasSelfVoice()}>
            <button
              type="button"
              class="ios-seg-btn"
              aria-pressed={status().settings.mute_self ? "true" : "false"}
              onClick={() => void toggleMuteSelf()}
            >
              Mute My Voice
            </button>
          </Show>
        </div>

        <div class="ios-card">
          <Show
            when={status().room_voices.length > 0}
            fallback={
              <div class="ios-empty">
                <strong>Listening for voices</strong>
                Anyone who speaks appears here as Guest 1, Guest 2, or teach familiar people in the Voices tab.
              </div>
            }
          >
            <ul class="ios-list" role="list">
              <For each={status().room_voices}>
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
        </div>
      </section>

      {/* Output Sound Controls (Native iOS Inset Grouped Rows) */}
      <section class="ios-section" aria-label="Output sound controls">
        <div class="ios-section-header">
          <h2 class="ios-section-title">Output</h2>
        </div>

        <div class="ios-card">
          <div class="ios-control-row">
            <div class="ios-control-head">
              <label for="isolation-strength-slider" class="ios-control-label">
                Voice Isolation
              </label>
              <span class="ios-control-val mono-tabular">{strengthPct()}%</span>
            </div>
            <input
              id="isolation-strength-slider"
              class="ios-slider"
              type="range"
              min="50"
              max="100"
              step="1"
              value={strengthPct()}
              style={{ "--slider-pct": sliderFillPct() }}
              onInput={(e) => setIsolationStrength(Number(e.currentTarget.value) / 100, false)}
              onChange={(e) => setIsolationStrength(Number(e.currentTarget.value) / 100, true)}
            />
            <div class="ios-slider-ticks">
              <span>Natural</span>
              <span>Max Focus</span>
            </div>
          </div>

          <div class="ios-divider" />

          <div class="ios-control-row">
            <div class="ios-control-head">
              <span class="ios-control-label">Clarity Boost</span>
              <span class="hero-latency-tag mono-tabular">2–6 kHz</span>
            </div>
            <div class="ios-segmented" role="group" aria-label="Clarity treble boost">
              {(["off", "mild", "strong"] as TrebleBoost[]).map((level) => (
                <button
                  type="button"
                  class="ios-seg-btn"
                  aria-pressed={status().settings.treble_boost === level ? "true" : "false"}
                  onClick={() => setTrebleBoost(level)}
                >
                  {level === "off" ? "Off" : level === "mild" ? "Mild" : "Strong"}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      <SaveGuestDialog
        guest={guestToSave()}
        onConfirm={promoteGuest}
        onClose={() => setGuestToSave(null)}
      />
    </div>
  );
}
