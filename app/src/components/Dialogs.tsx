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
      <h1 id="save-guest-title" style={{ margin: "0 0 12px", "font-size": "1.3rem" }}>
        Save {props.guest?.name ?? "Guest"} to Voicebook
      </h1>
      <p style={{ margin: "0 0 12px", color: "var(--text-secondary)" }}>
        Give this voice a permanent name so VoiceLock recognizes them next time.
      </p>
      <form onSubmit={handleSubmit}>
        <div class="field-group">
          <label for="guest-name-input" style={{ "font-weight": "700" }}>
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
            autofocus
          />
        </div>
        <label class="checkbox-label" for="guest-self-check">
          <input
            id="guest-self-check"
            type="checkbox"
            checked={isSelf()}
            onChange={(e) => setIsSelf(e.currentTarget.checked)}
          />
          <span>This is my own voice</span>
        </label>
        <div class="dialog-actions">
          <button type="button" class="btn" onClick={() => props.onClose()}>
            Cancel
          </button>
          <button type="submit" class="btn btn-primary" disabled={!name().trim()}>
            Save Voice
          </button>
        </div>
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
      <h1 id="delete-voice-title" style={{ margin: "0 0 10px", "font-size": "1.3rem" }}>
        Delete &ldquo;{props.profileName}&rdquo;?
      </h1>
      <p style={{ margin: "0 0 18px", color: "var(--text-secondary)" }}>
        This removes their saved voiceprint and preview clip from this device.
      </p>
      <div class="dialog-actions">
        <button type="button" class="btn" autofocus onClick={() => props.onClose()}>
          Cancel
        </button>
        <button
          type="button"
          class="btn btn-danger"
          onClick={async () => {
            await props.onConfirm();
            props.onClose();
          }}
        >
          Delete Voice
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
      <h1 id="settings-title" style={{ margin: "0 0 14px", "font-size": "1.35rem" }}>
        Audio &amp; Engine Settings
      </h1>

      <label class="checkbox-label" for="bt-mic-override">
        <input
          id="bt-mic-override"
          type="checkbox"
          checked={props.status.settings.prefer_bluetooth_mic}
          onChange={(e) => void props.onToggleBluetoothMic(e.currentTarget.checked)}
        />
        <span>Use Bluetooth Headset Mic (Lower Quality)</span>
      </label>
      <p style={{ margin: "4px 0 16px", color: "var(--text-muted)", "font-size": "0.9rem" }}>
        Off by default so iPhone captures 48 kHz audio from the built-in mic while AirPods play wideband A2DP audio.
      </p>

      <dl
        style={{
          margin: 0,
          display: "grid",
          "grid-template-columns": "auto 1fr",
          gap: "8px 14px",
          background: "var(--bg-canvas)",
          padding: "14px",
          "border-radius": "12px",
          border: "1px solid var(--border-subtle)",
        }}
      >
        <dt style={{ color: "var(--text-muted)" }}>Model</dt>
        <dd style={{ margin: 0, "font-weight": "600" }}>{props.status.model_name}</dd>
        <dt style={{ color: "var(--text-muted)" }}>Speed</dt>
        <dd style={{ margin: 0, "font-weight": "600" }}>
          {props.status.latency_ms.toFixed(1)} ms / hop (RTF {props.status.rtf.toFixed(2)})
        </dd>
        <dt style={{ color: "var(--text-muted)" }}>Audio Rate</dt>
        <dd style={{ margin: 0, "font-weight": "600" }}>
          {(props.status.route.sample_rate_hz / 1000).toFixed(1)} kHz HW → 16 kHz ML
        </dd>
        <dt style={{ color: "var(--text-muted)" }}>Captions Sink</dt>
        <dd style={{ margin: 0, "font-weight": "600" }}>
          {props.status.sink_attached ? "Connected" : "Ready (v2 IsolatedAudioSink hook)"}
        </dd>
      </dl>

      <div class="dialog-actions">
        <button type="button" class="btn btn-primary" autofocus onClick={() => props.onClose()}>
          Done
        </button>
      </div>
    </dialog>
  );
}
