import { Show } from "solid-js";
import type { AudioRouteInfo } from "../types";
import { AlertIcon, HeadphonesIcon, SpeakerIcon } from "./Icons";

interface AudioRoutePillProps {
  route: AudioRouteInfo;
}

export function AudioRoutePill(props: AudioRoutePillProps) {
  return (
    <div>
      <div
        class="route-pill"
        aria-label={`Audio route: ${props.route.input_name} to ${props.route.output_name}`}
      >
        <Show when={props.route.headphones_connected} fallback={<SpeakerIcon />}>
          <HeadphonesIcon />
        </Show>
        <span>
          {props.route.input_name} → {props.route.output_name}
        </span>
      </div>

      <Show when={props.route.feedback_detected}>
        <div role="alert" class="warning-banner danger">
          <AlertIcon />
          <span>
            Acoustic feedback detected — output muted automatically. Connect AirPods or wired headphones.
          </span>
        </div>
      </Show>

      <Show when={!props.route.headphones_connected && !props.route.feedback_detected}>
        <div role="status" class="warning-banner">
          <HeadphonesIcon />
          <span>
            No headphones connected. Use AirPods or wired headphones to avoid echo and feedback.
          </span>
        </div>
      </Show>
    </div>
  );
}
