import { Show } from "solid-js";
import type { AudioRouteInfo } from "../types";

interface AudioRoutePillProps {
  route: AudioRouteInfo;
}

export function AudioRoutePill(props: AudioRoutePillProps) {
  return (
    <div>
      <div class="route-pill" aria-label={`Audio route: ${props.route.input_name} to ${props.route.output_name}`}>
        <span aria-hidden="true">{props.route.headphones_connected ? "🎧" : "🔊"}</span>
        <span>
          {props.route.input_name} → {props.route.output_name}
        </span>
      </div>

      <Show when={props.route.feedback_detected}>
        <div role="alert" class="warning-banner danger" style={{ "margin-top": "10px" }}>
          <span aria-hidden="true">⚠️</span>
          <span>
            Acoustic feedback detected — output muted automatically. Connect AirPods or wired headphones.
          </span>
        </div>
      </Show>

      <Show when={!props.route.headphones_connected && !props.route.feedback_detected}>
        <div role="status" class="warning-banner" style={{ "margin-top": "10px" }}>
          <span aria-hidden="true">🎧</span>
          <span>
            No headphones detected. Connect AirPods or wired headphones to prevent echo and feedback.
          </span>
        </div>
      </Show>
    </div>
  );
}
