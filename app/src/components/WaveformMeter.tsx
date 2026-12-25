import { For } from "solid-js";
import type { EnrollmentStatus } from "../types";

interface WaveformMeterProps {
  enrollment: EnrollmentStatus;
}

const TARGET_SEC = 12;
const MIN_SEC = 4;
const RING_RADIUS = 38;
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS;

export function WaveformMeter(props: WaveformMeterProps) {
  const progress = () => Math.min(1, props.enrollment.speech_sec / TARGET_SEC);
  const dashOffset = () => RING_CIRCUMFERENCE * (1 - progress());

  const helperText = () => {
    if (props.enrollment.noisy_room) {
      return "Noisy room detected — hold phone a bit closer";
    }
    if (props.enrollment.speech_sec >= MIN_SEC) {
      return "Great voice sample! Keep talking or tap Save Voice";
    }
    return "Listening… keep talking naturally";
  };

  return (
    <div class="waveform-box">
      <div style={{ display: "flex", "align-items": "center", gap: "18px" }}>
        <svg
          width="92"
          height="92"
          viewBox="0 0 92 92"
          role="img"
          aria-label={`Recorded ${props.enrollment.speech_sec.toFixed(1)} seconds of speech`}
        >
          <circle
            cx="46"
            cy="46"
            r={RING_RADIUS}
            fill="none"
            stroke="var(--border-subtle)"
            stroke-width="8"
          />
          <circle
            cx="46"
            cy="46"
            r={RING_RADIUS}
            fill="none"
            stroke={props.enrollment.speech_sec >= MIN_SEC ? "var(--speaking)" : "var(--accent)"}
            stroke-width="8"
            stroke-linecap="round"
            stroke-dasharray={`${RING_CIRCUMFERENCE}`}
            stroke-dashoffset={`${dashOffset()}`}
            transform="rotate(-90 46 46)"
          />
          <text
            x="46"
            y="51"
            text-anchor="middle"
            fill="var(--text-primary)"
            font-size="18"
            font-weight="700"
          >
            {props.enrollment.speech_sec.toFixed(1)}s
          </text>
        </svg>

        <div>
          <div style={{ "font-weight": "700", "font-size": "1.02rem" }}>{helperText()}</div>
          <div style={{ color: "var(--text-muted)", "font-size": "0.9rem", "margin-top": "4px" }}>
            Min 4 s • Recommended 10–15 s • SNR {props.enrollment.snr_db.toFixed(0)} dB
          </div>
        </div>
      </div>

      <div class="waveform-bars" aria-hidden="true">
        <For each={props.enrollment.waveform}>
          {(bar) => (
            <div
              class="waveform-bar"
              style={{ height: `${Math.max(8, Math.round(bar * 54))}px` }}
            />
          )}
        </For>
      </div>
    </div>
  );
}
