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
    <div class="main-scroll">
      <button type="button" class="ios-cta-btn" onClick={() => void openNewEnrollment()}>
        <PlusIcon />
        <span>Teach a New Voice</span>
      </button>

      <section class="ios-section" aria-label="Saved voices">
        <div class="ios-section-header">
          <h2 class="ios-section-title">Saved Voices</h2>
        </div>

        <div class="ios-card">
          <Show
            when={voices().length > 0}
            fallback={
              <div class="ios-empty">
                <strong>No saved voices yet</strong>
                Record 10–15 seconds of someone speaking so HearUs can recognize and isolate their voice in noisy rooms.
              </div>
            }
          >
            <ul class="ios-list" role="list">
              <For each={voices()}>
                {(profile) => (
                  <li class="profile-item" style={{ "border-bottom": "0.5px solid var(--border-hairline)" }}>
                    <div class="profile-top">
                      <div class="voice-row-left">
                        <div
                          class="ios-avatar"
                          style={{ "border-color": profile.avatar_color }}
                          aria-hidden="true"
                        >
                          {profile.name.slice(0, 2).toUpperCase()}
                        </div>
                        <div class="voice-row-meta">
                          <Show
                            when={editingId() === profile.id}
                            fallback={
                              <div class="voice-row-name">
                                <span>{profile.name}</span>
                                <Show when={profile.is_self}>
                                  <span class="ios-tag">Me</span>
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
                              <button type="submit" class="ios-capsule-btn primary">
                                Save
                              </button>
                            </form>
                          </Show>

                          <div class="voice-row-sub mono-tabular">
                            {qualityLabel(profile.quality_score)} · {Math.round(profile.enrolled_speech_sec)}s
                          </div>
                        </div>
                      </div>

                      <button
                        type="button"
                        class="ios-capsule-btn"
                        aria-label={`Play 2-second preview for ${profile.name}`}
                        onClick={() => void previewSavedVoice(profile.id)}
                      >
                        <PlayIcon />
                        <span class="mono-tabular">2s</span>
                      </button>
                    </div>

                    <div class="profile-btn-row">
                      <button
                        type="button"
                        class="profile-mini-btn"
                        onClick={() => void openRenew(profile)}
                      >
                        Renew
                      </button>
                      <button
                        type="button"
                        class="profile-mini-btn"
                        onClick={() => {
                          setEditingId(profile.id);
                          setEditName(profile.name);
                        }}
                      >
                        Rename
                      </button>
                      <button
                        type="button"
                        class={`profile-mini-btn ${profile.is_self ? "active" : ""}`}
                        aria-pressed={profile.is_self ? "true" : "false"}
                        onClick={() => void toggleSelfVoice(profile.id, !profile.is_self)}
                      >
                        {profile.is_self ? "My Voice" : "Set Me"}
                      </button>
                      <button
                        type="button"
                        class="profile-mini-btn danger"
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
        </div>
      </section>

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
    </div>
  );
}
