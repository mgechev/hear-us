import { createEffect, createSignal } from "solid-js";
import type { EngineStatus, RoomVoice } from "../types";

interface SaveGuestDialogProps {
  guest: RoomVoice | null;
  onConfirm: (guestId: string, name: string, isSelf: boolean) => Promise<void>;
  onClose: () => void;
}

export function SaveGuestDialog(props: SaveGuestDialogProps) {
  let dialogRef: HTMLDialogElement | undefined;
  const [name, setName] = createSignal("");
  const [isSelf, setIsSelf] = createSignal(false);

  createEffect(
    () => props.guest,
    (guest) => {
      const dlg = dialogRef;
      if (!dlg) return;
      if (guest) {
        setName("");
        setIsSelf(false);
        if (!dlg.open) dlg.showModal();
      } else if (dlg.open) {
        dlg.close();
      }
    },
  );

  async function handleSubmit(e: Event) {
    e.preventDefault();
    if (!props.guest || !name().trim()) return;
    await props.onConfirm(props.guest.id, name().trim(), isSelf());
    props.onClose();
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="save-guest-title"
      onCancel={(e) => {
        e.preventDefault();
        props.onClose();
      }}
    >
      <div class="sheet-grabber" aria-hidden="true" />
      <form onSubmit={handleSubmit}>
        <div class="sheet-header">
          <button type="button" class="sheet-nav-btn" onClick={() => props.onClose()}>
            Cancel
          </button>
          <h1 id="save-guest-title" class="sheet-title">
            Save {props.guest?.name ?? "Guest"}
          </h1>
          <button type="submit" class="sheet-nav-btn primary" disabled={!name().trim()}>
            Save
          </button>
        </div>

        <p style={{ margin: "0 0 12px", color: "var(--text-secondary)", "font-size": "14px" }}>
          Give this voice a name so HearUs recognizes them automatically next time.
        </p>

        <div class="field-group">
          <label for="guest-name-input" class="field-label">
            Name
          </label>
          <input
            id="guest-name-input"
            class="text-input"
            type="text"
            autocomplete="given-name"
            placeholder="e.g. Elena, Alex"
            value={name()}
            onInput={(e) => setName(e.currentTarget.value)}
            required
          />
        </div>

        <label class="ios-switch-row" for="guest-self-check">
          <span>This is my own voice</span>
          <input
            id="guest-self-check"
            type="checkbox"
            checked={isSelf()}
            onChange={(e) => setIsSelf(e.currentTarget.checked)}
          />
        </label>
      </form>
    </dialog>
  );
}

interface ConfirmDeleteDialogProps {
  profileName: string | null;
  onConfirm: () => Promise<void>;
  onClose: () => void;
}

export function ConfirmDeleteDialog(props: ConfirmDeleteDialogProps) {
  let dialogRef: HTMLDialogElement | undefined;

  createEffect(
    () => props.profileName,
    (profileName) => {
      const dlg = dialogRef;
      if (!dlg) return;
      if (profileName) {
        if (!dlg.open) dlg.showModal();
      } else if (dlg.open) {
        dlg.close();
      }
    },
  );

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="delete-voice-title"
      onCancel={(e) => {
        e.preventDefault();
        props.onClose();
      }}
    >
      <div class="sheet-grabber" aria-hidden="true" />
      <h1 id="delete-voice-title" class="sheet-title" style={{ "margin-bottom": "8px" }}>
        Delete &ldquo;{props.profileName}&rdquo;?
      </h1>
      <p
        style={{
          margin: "0 0 18px",
          color: "var(--text-secondary)",
          "font-size": "14px",
          "text-align": "center",
        }}
      >
        This removes their saved voiceprint and preview clip from this device.
      </p>
      <div class="dialog-actions" style={{ display: "grid", "grid-template-columns": "1fr 1fr" }}>
        <button type="button" class="ios-capsule-btn" autofocus onClick={() => props.onClose()}>
          Cancel
        </button>
        <button
          type="button"
          class="profile-mini-btn danger"
          style={{ height: "36px", "border-radius": "9999px", "font-size": "14px" }}
          onClick={async () => {
            await props.onConfirm();
            props.onClose();
          }}
        >
          Delete
        </button>
      </div>
    </dialog>
  );
}

interface SettingsDialogProps {
  open: boolean;
  status: EngineStatus;
  onToggleBluetoothMic: (enabled: boolean) => Promise<void>;
  onClose: () => void;
}

export function SettingsDialog(props: SettingsDialogProps) {
  let dialogRef: HTMLDialogElement | undefined;

  createEffect(
    () => props.open,
    (open) => {
      const dlg = dialogRef;
      if (!dlg) return;
      if (open) {
        if (!dlg.open) dlg.showModal();
      } else if (dlg.open) {
        dlg.close();
      }
    },
  );

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="settings-title"
      onCancel={(e) => {
        e.preventDefault();
        props.onClose();
      }}
    >
      <div class="sheet-grabber" aria-hidden="true" />
      <div class="sheet-header">
        <span style={{ "min-width": "64px" }} aria-hidden="true" />
        <h1 id="settings-title" class="sheet-title">
          Audio Settings
        </h1>
        <button
          type="button"
          class="sheet-nav-btn primary"
          autofocus
          onClick={() => props.onClose()}
        >
          Done
        </button>
      </div>

      <label class="ios-switch-row" for="bt-mic-override">
        <span>Use Bluetooth Headset Mic</span>
        <input
          id="bt-mic-override"
          type="checkbox"
          checked={props.status.settings.prefer_bluetooth_mic}
          onChange={(e) => void props.onToggleBluetoothMic(e.currentTarget.checked)}
        />
      </label>
      <p style={{ margin: "6px 4px 0", color: "var(--text-muted)", "font-size": "12.5px" }}>
        Keep off for highest quality: uses iPhone&apos;s 48 kHz mic while playing wideband A2DP audio to AirPods.
      </p>

      <dl class="telemetry-dl">
        <dt>Engine</dt>
        <dd>{props.status.model_name}</dd>
        <dt>Latency</dt>
        <dd class="mono-tabular">
          {props.status.latency_ms.toFixed(1)} ms · RTF {props.status.rtf.toFixed(2)}
        </dd>
        <dt>Sample Rate</dt>
        <dd class="mono-tabular">
          {(props.status.route.sample_rate_hz / 1000).toFixed(1)} kHz → 16 kHz
        </dd>
        <dt>Captions Sink</dt>
        <dd>{props.status.sink_attached ? "Connected" : "Ready (v2 hook)"}</dd>
      </dl>
    </dialog>
  );
}
