import { Show, createEffect, createSignal } from "solid-js";
import type { EnrollmentStatus, VoiceProfile } from "../types";
import { WaveformMeter } from "./WaveformMeter";

interface EnrollDialogProps {
  open: boolean;
  renewTarget: VoiceProfile | null;
  enrollment: EnrollmentStatus;
  onSave: (name: string, isSelf: boolean, append: boolean) => Promise<void>;
  onCancel: () => Promise<void>;
}

export function EnrollDialog(props: EnrollDialogProps) {
  let dialogRef: HTMLDialogElement | undefined;
  const [name, setName] = createSignal("");
  const [isSelf, setIsSelf] = createSignal(false);
  const [appendMode, setAppendMode] = createSignal(true);
  const [saving, setSaving] = createSignal(false);

  createEffect(
    () => ({ open: props.open, target: props.renewTarget }),
    ({ open, target }) => {
      const dlg = dialogRef;
      if (!dlg) return;
      if (open) {
        setName(target?.name ?? "");
        setIsSelf(target?.is_self ?? false);
        setAppendMode(true);
        if (!dlg.open) dlg.showModal();
      } else if (dlg.open) {
        dlg.close();
      }
    },
  );

  const canSave = () =>
    !saving() &&
    (props.renewTarget !== null || name().trim().length > 0) &&
    props.enrollment.speech_sec >= 0.5;

  async function handleSubmit(e: Event) {
    e.preventDefault();
    if (!canSave()) return;
    setSaving(true);
    try {
      const finalName = props.renewTarget ? props.renewTarget.name : name().trim();
      await props.onSave(finalName, isSelf(), appendMode());
    } finally {
      setSaving(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="enroll-dialog-title"
      onCancel={(e) => {
        e.preventDefault();
        void props.onCancel();
      }}
    >
      <h1 id="enroll-dialog-title" style={{ margin: "0 0 14px", "font-size": "1.35rem" }}>
        {props.renewTarget ? `Renew Voice: ${props.renewTarget.name}` : "Teach a New Voice"}
      </h1>

      <WaveformMeter enrollment={props.enrollment} />

      <form onSubmit={handleSubmit}>
        <Show when={!props.renewTarget}>
          <div class="field-group">
            <label for="voice-name-input" style={{ "font-weight": "700" }}>
              Person&apos;s Name
            </label>
            <input
              id="voice-name-input"
              class="text-input"
              type="text"
              autocomplete="given-name"
              placeholder="e.g. Mom, Dad, Minko"
              value={name()}
              onInput={(e) => setName(e.currentTarget.value)}
              required
              autofocus
            />
          </div>

          <label class="checkbox-label" for="voice-is-self-checkbox">
            <input
              id="voice-is-self-checkbox"
              type="checkbox"
              checked={isSelf()}
              onChange={(e) => setIsSelf(e.currentTarget.checked)}
            />
            <span>This is my own voice (enables Mute My Voice)</span>
          </label>
        </Show>

        <Show when={props.renewTarget}>
          <fieldset
            style={{
              border: "1px solid var(--border-subtle)",
              "border-radius": "12px",
              padding: "12px",
              "margin-top": "14px",
            }}
          >
            <legend style={{ "font-weight": "700", padding: "0 6px" }}>Update Mode</legend>
            <label class="checkbox-label" for="renew-append-radio">
              <input
                id="renew-append-radio"
                type="radio"
                name="renew-mode"
                checked={appendMode()}
                onChange={() => setAppendMode(true)}
              />
              <span>Add more samples (recommended)</span>
            </label>
            <label class="checkbox-label" for="renew-replace-radio">
              <input
                id="renew-replace-radio"
                type="radio"
                name="renew-mode"
                checked={!appendMode()}
                onChange={() => setAppendMode(false)}
              />
              <span>Re-record from scratch</span>
            </label>
          </fieldset>
        </Show>

        <div class="dialog-actions">
          <button type="button" class="btn" onClick={() => void props.onCancel()}>
            Cancel
          </button>
          <button type="submit" class="btn btn-primary" disabled={!canSave()}>
            {saving() ? "Saving…" : "Save Voice"}
          </button>
        </div>
      </form>
    </dialog>
  );
}
