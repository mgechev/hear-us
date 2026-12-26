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
  if (state === "speaking") return "Speaking now";
  if (state === "quiet") return "Recently heard";
  return "Listening for…";
}

export function VoiceCard(props: VoiceCardProps) {
  const isSpeaking = () => props.voice.state === "speaking";

  return (
    <li class="ios-list-item">
      <button
        type="button"
        class="voice-row-btn"
        aria-pressed={props.voice.selected ? "true" : "false"}
        onClick={() => props.onToggle(props.voice)}
      >
        <div class="voice-row-left">
          <div
            class={`ios-avatar ${isSpeaking() ? "speaking" : ""}`}
            style={{ "border-color": isSpeaking() ? undefined : props.voice.avatar_color }}
            aria-hidden="true"
          >
            {initialsOf(props.voice.name)}
          </div>
          <div class="voice-row-meta">
            <div class="voice-row-name">
              <span>{props.voice.name}</span>
              <Show when={props.voice.is_self}>
                <span class="ios-tag">Me</span>
              </Show>
            </div>
            <div class={`voice-row-sub ${isSpeaking() ? "speaking" : ""}`}>
              {props.voice.selected ? "Focused" : stateLabel(props.voice.state)}
            </div>
          </div>
        </div>

        <span
          class={`ios-check-circle ${props.voice.selected ? "checked" : ""}`}
          aria-hidden="true"
        >
          <CheckIcon />
        </span>
      </button>

      <Show when={props.voice.is_guest}>
        <button
          type="button"
          class="guest-inline-save"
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
