import { For, Show, createSignal } from "solid-js";
import { ConfirmDeleteDialog } from "../components/Dialogs";
import { EnrollDialog } from "../components/EnrollDialog";
import { PlayIcon, PlusIcon } from "../components/Icons";
import {
  abortEnrollment,
  beginEnrollment,
  previewSavedVoice,
  removeSavedVoice,
  renameSavedVoice,
  saveEnrollment,
  status,
  toggleSelfVoice,
  voices,
} from "../state/store";
import type { VoiceProfile } from "../types";

function qualityLabel(score: number): string {
  if (score >= 0.8) return "Strong";
  if (score >= 0.6) return "Good";
  return "Basic";
}

export function VoicesScreen() {
  const [enrollOpen, setEnrollOpen] = createSignal(false);
  const [renewTarget, setRenewTarget] = createSignal<VoiceProfile | null>(null);
  const [editingId, setEditingId] = createSignal<string | null>(null);
  const [editName, setEditName] = createSignal("");
  const [deleteTarget, setDeleteTarget] = createSignal<VoiceProfile | null>(null);

  async function openNewEnrollment() {
    setRenewTarget(null);
    setEnrollOpen(true);
    await beginEnrollment(null);
  }

  async function openRenew(profile: VoiceProfile) {
    setRenewTarget(profile);
    setEnrollOpen(true);
    await beginEnrollment(profile.id);
  }

  async function closeEnrollment() {
    setEnrollOpen(false);
    await abortEnrollment();
  }

  async function handleSaveEnrollment(name: string, isSelf: boolean, append: boolean) {
    await saveEnrollment(name, isSelf, append);
    setEnrollOpen(false);
  }

  async function commitRename(id: string) {
    const trimmed = editName().trim();
    if (trimmed) {
      await renameSavedVoice(id, trimmed);
    }
    setEditingId(null);
  }

  return (
    <section aria-label="Saved voices">
      <button
        type="button"
        class="btn btn-primary"
        style={{ width: "100%", "min-block-size": "48px" }}
        onClick={() => void openNewEnrollment()}
      >
        <PlusIcon />
        <span>Teach a New Voice</span>
      </button>

      <Show
        when={voices().length > 0}
        fallback={
          <div class="empty-state" style={{ "margin-top": "14px" }}>
            <p style={{ margin: "0 0 6px", "font-weight": "600", color: "var(--text-primary)" }}>
              No saved voices yet
            </p>
            <p style={{ margin: 0, color: "var(--text-muted)" }}>
              Record 10–15 seconds of a family member or friend speaking so HearUs can lock onto their voice in noisy restaurants.
            </p>
          </div>
        }
      >
        <ul class="voices-list" role="list">
          <For each={voices()}>
            {(profile) => (
              <li class="profile-card">
                <div class="profile-header">
                  <div class="profile-meta">
                    <div class="voice-avatar" aria-hidden="true">
                      {profile.name.slice(0, 2).toUpperCase()}
                      <span
                        class="voice-avatar-dot"
                        style={{ "background-color": profile.avatar_color }}
                      />
                    </div>
                    <div>
                      <Show
                        when={editingId() === profile.id}
                        fallback={
                          <div class="voice-name">
                            {profile.name}
                            <Show when={profile.is_self}>
                              {" "}
                              <span class="voice-state-badge selected">My Voice</span>
                            </Show>
                          </div>
                        }
                      >
                        <form
                          style={{ display: "flex", gap: "8px", "align-items": "center" }}
                          onSubmit={(e) => {
                            e.preventDefault();
                            void commitRename(profile.id);
                          }}
                        >
                          <label for={`rename-${profile.id}`} class="visually-hidden">
                            Rename {profile.name}
                          </label>
                          <input
                            id={`rename-${profile.id}`}
                            class="text-input"
                            type="text"
                            value={editName()}
                            onInput={(e) => setEditName(e.currentTarget.value)}
                            autofocus
                          />
                          <button type="submit" class="btn btn-primary">
                            Save
                          </button>
                        </form>
                      </Show>

                      <div
                        class="mono-tabular"
                        style={{ color: "var(--text-muted)", "font-size": "0.78rem", "margin-top": "2px" }}
                      >
                        {qualityLabel(profile.quality_score)} · {Math.round(profile.enrolled_speech_sec)}s enrolled
                      </div>
                    </div>
                  </div>

                  <button
                    type="button"
                    class="btn"
                    aria-label={`Play 2-second preview for ${profile.name}`}
                    onClick={() => void previewSavedVoice(profile.id)}
                  >
                    <PlayIcon />
                    <span class="mono-tabular">2s</span>
                  </button>
                </div>

                <div class="profile-actions">
                  <button type="button" class="btn" onClick={() => void openRenew(profile)}>
                    Renew
                  </button>

                  <button
                    type="button"
                    class="btn"
                    onClick={() => {
                      setEditingId(profile.id);
                      setEditName(profile.name);
                    }}
                  >
                    Rename
                  </button>

                  <button
                    type="button"
                    class="btn"
                    aria-pressed={profile.is_self ? "true" : "false"}
                    onClick={() => void toggleSelfVoice(profile.id, !profile.is_self)}
                  >
                    {profile.is_self ? "Unmark Me" : "Mark as Me"}
                  </button>

                  <button
                    type="button"
                    class="btn btn-danger"
                    aria-label={`Delete ${profile.name}`}
                    onClick={() => setDeleteTarget(profile)}
                  >
                    Delete
                  </button>
                </div>
              </li>
            )}
          </For>
        </ul>
      </Show>

      <EnrollDialog
        open={enrollOpen()}
        renewTarget={renewTarget()}
        enrollment={status().enrollment}
        onSave={handleSaveEnrollment}
        onCancel={closeEnrollment}
      />

      <ConfirmDeleteDialog
        profileName={deleteTarget()?.name ?? null}
        onConfirm={async () => {
          const target = deleteTarget();
          if (target) {
            await removeSavedVoice(target.id, target.name);
          }
        }}
        onClose={() => setDeleteTarget(null)}
      />
    </section>
  );
}
