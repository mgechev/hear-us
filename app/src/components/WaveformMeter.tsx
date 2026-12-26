import { For } from "solid-js";
import type { EnrollmentStatus } from "../types";

interface WaveformMeterProps {
  enrollment: EnrollmentStatus;
}

const TARGET_SEC = 12;
const MIN_SEC = 4;
const RING_RADIUS = 34;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

export function WaveformMeter(props: WaveformMeterProps) {
  const progress = () => Math.min(1, props.enrollment.speech_sec / TARGET_SEC);
  const dashOffset = () => RING_CIRCUMFERENCE * (1 - progress());

  const helperText = () => {
    if (props.enrollment.noisy_room) {
      return "Noisy room detected — hold phone closer";
    }
    if (props.enrollment.speech_sec >= MIN_SEC) {
      return "Good sample captured — keep talking or save";
    }
    return "Listening… speak naturally";
  };

  return (
    <div class="waveform-box">
      <div style={{ display: "flex", "align-items": "center", gap: "16px", width: "100%" }}>
        <svg
          width="82"
          height="82"
          viewBox="0 0 82 82"
          role="img"
          aria-label={`Recorded ${props.enrollment.speech_sec.toFixed(1)} seconds of speech`}
          style={{ "flex-shrink": "0" }}
        >
          <circle
            cx="41"
            cy="41"
            r={RING_RADIUS}
            fill="none"
            stroke="var(--border-strong)"
            stroke-width="6"
          />
          <circle
            cx="41"
            cy="41"
            r={RING_RADIUS}
            fill="none"
            stroke={props.enrollment.speech_sec >= MIN_SEC ? "var(--status-success)" : "var(--accent-primary)"}
            stroke-width="6"
            stroke-linecap="round"
            stroke-dasharray={`${RING_CIRCUMFERENCE}`}
            stroke-dashoffset={`${dashOffset()}`}
            transform="rotate(-90 41 41)"
          />
          <text
            x="41"
            y="46"
            text-anchor="middle"
            fill="var(--text-primary)"
            font-size="15"
            font-weight="600"
            class="mono-tabular"
          >
            {props.enrollment.speech_sec.toFixed(1)}s
          </text>
        </svg>

        <div>
          <div style={{ "font-weight": "600", "font-size": "0.92rem", color: "var(--text-primary)" }}>
            {helperText()}
          </div>
          <div
            class="mono-tabular"
            style={{ color: "var(--text-muted)", "font-size": "0.78rem", "margin-top": "4px" }}
          >
            Min 4s · Target 10–15s · SNR {props.enrollment.snr_db.toFixed(0)} dB
          </div>
        </div>
      </div>

      <div class="waveform-bars" aria-hidden="true">
        <For each={props.enrollment.waveform}>
          {(bar) => (
            <div
              class="waveform-bar"
              style={{ height: `${Math.max(6, Math.round(bar * 46))}px` }}
            />
          )}
        </For>
      </div>
    </div>
  );
}
