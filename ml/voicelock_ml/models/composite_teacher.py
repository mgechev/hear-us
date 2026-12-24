"""Apache-2.0 Composite SOTA Teacher: MossFormer2_SS_16K -> FRCRN_SE_16K -> WeSpeaker CAM++ Pos/Neg."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.models.speaker_encoder import PretrainedCAMPPlusEncoder


@dataclass(frozen=True)
class CompositeTeacherResult:
    """Isolated target, residual speech, and target-presence score from the SOTA Teacher."""

    isolated_wav: np.ndarray
    residual_wav: np.ndarray
    target_score: float
    target_present: bool


class VoiceLockCompositeTeacher:
    """Offline Apache-2.0 SOTA Teacher cascading MossFormer2 separation, FRCRN denoising, and CAM++."""

    def __init__(
        self,
        device: torch.device | str = "cuda",
        cache_workdir: str | Path = "/workspace",
        absent_threshold: float = 0.24,
        neg_weight: float = 0.55,
    ) -> None:
        from clearvoice import ClearVoice

        self.device = torch.device(device)
        self.absent_threshold = absent_threshold
        self.neg_weight = neg_weight
        prev_cwd = os.getcwd()
        try:
            os.chdir(str(cache_workdir))
            self._ss = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"]).models[0]
            self._se = ClearVoice(task="speech_enhancement", model_names=["FRCRN_SE_16K"]).models[0]
        finally:
            os.chdir(prev_cwd)
        self.speaker_encoder = PretrainedCAMPPlusEncoder().to(self.device).eval()

    @torch.no_grad()
    def embed(self, wav_1d: np.ndarray) -> torch.Tensor:
        """Return L2-normalized 512-dim frozen VoxCeleb2 CAM++ embedding [1, 512]."""
        t = torch.from_numpy(wav_1d.astype(np.float32)).unsqueeze(0).to(self.device)
        return self.speaker_encoder.embed_frozen(t)

    @torch.no_grad()
    def embed_bank(self, enrolls: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, bool]:
        """Average L2-normalized frozen CAM++ embeddings over valid enrollment clips [K, L]."""
        valid = [i for i, m in enumerate(mask) if float(m) > 0.5]
        if not valid:
            return torch.zeros((1, 512), device=self.device), False
        embs = [self.embed(enrolls[i]) for i in valid]
        mean_emb = F.normalize(torch.cat(embs, dim=0).mean(dim=0, keepdim=True), p=2, dim=-1)
        return mean_emb, True

    def _separate_two(self, wav_1d: np.ndarray) -> list[np.ndarray]:
        outs = self._ss.decode_data(wav_1d[None, :].astype(np.float32))
        return [np.asarray(o, dtype=np.float32).reshape(-1)[: len(wav_1d)] for o in outs]

    def _denoise(self, wav_1d: np.ndarray) -> np.ndarray:
        out = self._se.decode_data(wav_1d[None, :].astype(np.float32))
        return np.asarray(out, dtype=np.float32).reshape(-1)[: len(wav_1d)]

    @torch.no_grad()
    def extract(
        self,
        mixture: np.ndarray,
        pos_enrolls: np.ndarray,
        pos_mask: np.ndarray,
        neg_enrolls: np.ndarray | None = None,
        neg_mask: np.ndarray | None = None,
        recursive_3spk: bool = False,
    ) -> CompositeTeacherResult:
        """Separate mixture, denoise stems, and select target speaker via Positive-Negative CAM++ scoring."""
        pos_emb, has_pos = self.embed_bank(pos_enrolls, pos_mask)
        if not has_pos:
            zeros = np.zeros_like(mixture, dtype=np.float32)
            return CompositeTeacherResult(zeros, mixture.astype(np.float32), 0.0, False)

        has_neg = False
        neg_emb = torch.zeros_like(pos_emb)
        if neg_enrolls is not None and neg_mask is not None:
            neg_emb, has_neg = self.embed_bank(neg_enrolls, neg_mask)

        raw_stems = self._separate_two(mixture)
        stems = [self._denoise(s) for s in raw_stems]
        if recursive_3spk and len(stems) == 2:
            # Optional 2nd pass on lower-scoring stem if 3+ speakers are active
            embs_init = [self.embed(s) for s in stems]
            pos_sims = [float(F.cosine_similarity(e, pos_emb).item()) for e in embs_init]
            if max(pos_sims) < 0.45:
                sub = [self._denoise(s) for s in self._separate_two(raw_stems[int(np.argmax(pos_sims))])]
                stems = stems + sub

        best_idx = 0
        best_pos_sim = -1e9
        best_rank_score = -1e9
        for idx, stem in enumerate(stems):
            emb = self.embed(stem)
            s_pos = float(F.cosine_similarity(emb, pos_emb).item())
            s_neg = float(F.cosine_similarity(emb, neg_emb).item()) if has_neg else 0.0
            rank_score = s_pos - self.neg_weight * s_neg
            if rank_score > best_rank_score:
                best_rank_score = rank_score
                best_pos_sim = s_pos
                best_idx = idx

        # Target-absent gate uses positive similarity ONLY so negative prompts never falsely mute present targets.
        is_present = best_pos_sim >= self.absent_threshold
        isolated = stems[best_idx] if is_present else np.zeros_like(mixture, dtype=np.float32)
        other_stems = [s for i, s in enumerate(stems[:2]) if i != best_idx]
        residual = (
            np.sum(other_stems, axis=0).astype(np.float32)
            if other_stems
            else np.zeros_like(mixture, dtype=np.float32)
        )
        return CompositeTeacherResult(
            isolated_wav=isolated,
            residual_wav=residual,
            target_score=best_pos_sim,
            target_present=is_present,
        )
