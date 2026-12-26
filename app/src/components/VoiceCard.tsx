import { Show } from "solid-js";
import type { RoomVoice } from "../types";
import { CheckIcon } from "./Icons";

interface VoiceCardProps {
  voice: RoomVoice;
  onToggle: (voice: RoomVoice) => void;
  onSaveGuest: (voice: RoomVoice) => void;
}

function initialsOf(name: string): string {
  const parts = name.trim().split(/\s+/);
  if (parts.length === 0) return "?";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
}

function stateLabel(state: RoomVoice["state"]): string {
  if (state === "speaking") return "Speaking";
  if (state === "quiet") return "Quiet";
  return "Listening for…";
}

export function VoiceCard(props: VoiceCardProps) {
  const isSpeaking = () => props.voice.state === "speaking";

  return (
    <li class="voice-card-wrap">
      <button
        type="button"
        class={`voice-card ${isSpeaking() ? "speaking" : ""}`}
        aria-pressed={props.voice.selected ? "true" : "false"}
        onClick={() => props.onToggle(props.voice)}
      >
        <div class="voice-card-top">
          <div class="voice-avatar" aria-hidden="true">
            {initialsOf(props.voice.name)}
            <span
              class="voice-avatar-dot"
              style={{
                "background-color": isSpeaking() ? "var(--status-success)" : props.voice.avatar_color,
              }}
            />
          </div>
          <div class="voice-name">
            {props.voice.name}
            <Show when={props.voice.is_self}>
              {" "}
              <span class="voice-state-badge">Me</span>
            </Show>
          </div>
        </div>

        <div
          class={`voice-state-badge ${
            props.voice.selected ? "selected" : isSpeaking() ? "speaking" : ""
          }`}
        >
          <Show when={props.voice.selected}>
            <CheckIcon />
          </Show>
          <span>{props.voice.selected ? "Focused" : stateLabel(props.voice.state)}</span>
        </div>
      </button>

      <Show when={props.voice.is_guest}>
        <button
          type="button"
          class="guest-save-btn"
          aria-label={`Save ${props.voice.name} to Voicebook`}
          onClick={(e) => {
            e.stopPropagation();
            props.onSaveGuest(props.voice);
          }}
        >
          Save
        </button>
      </Show>
    </li>
  );
}
