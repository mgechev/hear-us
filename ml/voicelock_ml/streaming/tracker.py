"""Online familiar-voice hysteresis and persistent unfamiliar Guest N clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeakerState:
    """Snapshot of one tracked voice (familiar Voicebook contact or session Guest N)."""

    speaker_id: str
    label: str
    is_familiar: bool
    is_speaking: bool
    has_been_heard: bool
    confidence: float


class _FamiliarTrack:
    """EMA-smoothed onset/release hysteresis state for a single known contact."""

    def __init__(self, speaker_id: str, label: str) -> None:
        self.speaker_id = speaker_id
        self.label = label
        self.ema_prob = 0.0
        self.is_speaking = False
        self.has_been_heard = False
        self._onset_count = 0
        self._release_count = 0

    def update(
        self,
        prob: float,
        ema_alpha: float,
        onset_thresh: float,
        release_thresh: float,
        onset_chunks: int,
        release_chunks: int,
    ) -> SpeakerState:
        self.ema_prob = ema_alpha * prob + (1.0 - ema_alpha) * self.ema_prob
        if not self.is_speaking:
            self._onset_count = self._onset_count + 1 if self.ema_prob >= onset_thresh else 0
            if self._onset_count >= onset_chunks:
                self.is_speaking = True
                self.has_been_heard = True
                self._release_count = 0
        else:
            self._release_count = self._release_count + 1 if self.ema_prob < release_thresh else 0
            if self._release_count >= release_chunks:
                self.is_speaking = False
                self._onset_count = 0

        return SpeakerState(
            speaker_id=self.speaker_id,
            label=self.label,
            is_familiar=True,
            is_speaking=self.is_speaking,
            has_been_heard=self.has_been_heard,
            confidence=float(self.ema_prob),
        )


class _GuestCluster:
    """Running L2-normalized prototype cluster for an unfamiliar human (Guest N)."""

    def __init__(self, guest_num: int, initial_emb: np.ndarray) -> None:
        self.speaker_id = f"guest-{guest_num}"
        self.label = f"Guest {guest_num}"
        self.prototype = _l2_normalize(initial_emb)
        self.is_speaking = True
        self._silent_chunks = 0

    def update_match(self, emb: np.ndarray, momentum: float = 0.15) -> None:
        blended = (1.0 - momentum) * self.prototype + momentum * _l2_normalize(emb)
        self.prototype = _l2_normalize(blended)
        self.is_speaking = True
        self._silent_chunks = 0

    def tick_silent(self, release_chunks: int) -> None:
        self._silent_chunks += 1
        if self._silent_chunks >= release_chunks:
            self.is_speaking = False


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec.astype(np.float32, copy=True)
    return (vec / norm).astype(np.float32)


class OnlineSpeakerTracker:
    """Tracks all familiar contacts with debounce + assigns persistent Guest N labels."""

    def __init__(
        self,
        familiar_contacts: list[tuple[str, str]],
        ema_alpha: float = 0.45,
        onset_thresh: float = 0.55,
        release_thresh: float = 0.35,
        onset_chunks: int = 2,
        release_chunks: int = 4,
        guest_cosine_thresh: float = 0.62,
    ) -> None:
        self._ema_alpha = ema_alpha
        self._onset_thresh = onset_thresh
        self._release_thresh = release_thresh
        self._onset_chunks = onset_chunks
        self._release_chunks = release_chunks
        self._guest_thresh = guest_cosine_thresh
        self._familiar = {
            sid: _FamiliarTrack(sid, label) for sid, label in familiar_contacts
        }
        self._guests: list[_GuestCluster] = []

    def clear_guests(self) -> None:
        """Reset all heard unfamiliar Guest N entries (when switching rooms)."""
        self._guests.clear()

    def update(
        self,
        familiar_probs: dict[str, float],
        residual_embeddings: list[np.ndarray] | None = None,
    ) -> list[SpeakerState]:
        """Update tracker for one streaming chunk and return ordered SpeakerState list."""
        states: list[SpeakerState] = []
        for sid, track in self._familiar.items():
            prob = float(familiar_probs.get(sid, 0.0))
            states.append(
                track.update(
                    prob,
                    self._ema_alpha,
                    self._onset_thresh,
                    self._release_thresh,
                    self._onset_chunks,
                    self._release_chunks,
                )
            )

        matched_guest_indices = self._update_guests(residual_embeddings or [])
        for idx, guest in enumerate(self._guests):
            if idx not in matched_guest_indices:
                guest.tick_silent(self._release_chunks)
            states.append(
                SpeakerState(
                    speaker_id=guest.speaker_id,
                    label=guest.label,
                    is_familiar=False,
                    is_speaking=guest.is_speaking,
                    has_been_heard=True,
                    confidence=1.0 if guest.is_speaking else 0.0,
                )
            )
        return states

    def _update_guests(self, residual_embeddings: list[np.ndarray]) -> set[int]:
        matched: set[int] = set()
        for raw_emb in residual_embeddings:
            emb = _l2_normalize(raw_emb)
            best_idx, best_sim = -1, -1.0
            for idx, guest in enumerate(self._guests):
                if idx in matched:
                    continue
                sim = float(np.dot(emb, guest.prototype))
                if sim > best_sim:
                    best_idx, best_sim = idx, sim
            if best_idx >= 0 and best_sim >= self._guest_thresh:
                self._guests[best_idx].update_match(emb)
                matched.add(best_idx)
            else:
                self._guests.append(_GuestCluster(len(self._guests) + 1, emb))
                matched.add(len(self._guests) - 1)
        return matched
