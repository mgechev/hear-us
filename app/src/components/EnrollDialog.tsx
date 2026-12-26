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
      <div class="sheet-grabber" aria-hidden="true" />
      <form onSubmit={handleSubmit}>
        <div class="sheet-header">
          <button type="button" class="sheet-nav-btn" onClick={() => void props.onCancel()}>
            Cancel
          </button>
          <h1 id="enroll-dialog-title" class="sheet-title" tabindex="-1" autofocus>
            {props.renewTarget ? `Renew ${props.renewTarget.name}` : "New Voice"}
          </h1>
          <button type="submit" class="sheet-nav-btn primary" disabled={!canSave()}>
            {saving() ? "Saving…" : "Save"}
          </button>
        </div>

        <WaveformMeter enrollment={props.enrollment} />

        <Show when={!props.renewTarget}>
          <div class="field-group">
            <label for="voice-name-input" class="field-label">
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
            />
          </div>

          <label class="ios-switch-row" for="voice-is-self-checkbox">
            <span>This is my own voice</span>
            <input
              id="voice-is-self-checkbox"
              type="checkbox"
              checked={isSelf()}
              onChange={(e) => setIsSelf(e.currentTarget.checked)}
            />
          </label>
        </Show>

        <Show when={props.renewTarget}>
          <div class="field-group">
            <span class="field-label">Update Mode</span>
            <div class="ios-segmented" role="group" aria-label="Renew mode">
              <button
                type="button"
                class="ios-seg-btn"
                aria-pressed={appendMode() ? "true" : "false"}
                onClick={() => setAppendMode(true)}
              >
                Add Samples
              </button>
              <button
                type="button"
                class="ios-seg-btn"
                aria-pressed={!appendMode() ? "true" : "false"}
                onClick={() => setAppendMode(false)}
              >
                Re-Record
              </button>
            </div>
          </div>
        </Show>
      </form>
    </dialog>
  );
}
