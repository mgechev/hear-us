"""Standardized acoustic, intelligibility, timing, and speaker-ID evaluation metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.losses.sisdr import si_sdr

EPS = 1e-8


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregate benchmark results logged into ml/BENCHMARKS.md."""

    benchmark: str
    num_samples: int
    sisdri_db: float
    pesq_wb: float | None
    estoi: float | None
    wer_pct: float | None
    timing_f1: float | None
    spk_sim: float | None
    absent_suppression_db: float | None
    top1_spk_id_pct: float | None


def compute_sisdr_improvement(est: np.ndarray, target: np.ndarray, mixture: np.ndarray) -> float:
    """Compute SI-SDR improvement (SI-SDRi in dB) of estimate over unprocessed mixture."""
    est_t = torch.from_numpy(est.astype(np.float32)).unsqueeze(0)
    tgt_t = torch.from_numpy(target.astype(np.float32)).unsqueeze(0)
    mix_t = torch.from_numpy(mixture.astype(np.float32)).unsqueeze(0)
    return float((si_sdr(est_t, tgt_t) - si_sdr(mix_t, tgt_t)).item())


def compute_target_absent_suppression_db(est: np.ndarray, mixture: np.ndarray) -> float:
    """Compute positive dB attenuation achieved when target speaker is absent (higher = better)."""
    mix_e = float(np.mean(np.square(mixture, dtype=np.float64))) + EPS
    est_e = float(np.mean(np.square(est, dtype=np.float64))) + EPS
    return float(10.0 * np.log10(mix_e / est_e))


def compute_pesq(est: np.ndarray, target: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float | None:
    """Compute wideband PESQ score (returns None cleanly if audio is silent or invalid)."""
    try:
        from pesq import pesq

        return float(pesq(sample_rate, target.astype(np.float32), est.astype(np.float32), "wb"))
    except Exception:
        return None


def compute_estoi(est: np.ndarray, target: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float | None:
    """Compute Extended STOI intelligibility score in [0, 1]."""
    try:
        from pystoi import stoi

        return float(stoi(target.astype(np.float32), est.astype(np.float32), sample_rate, extended=True))
    except Exception:
        return None


def compute_timing_f1(
    est: np.ndarray,
    target: np.ndarray,
    frame_samples: int = 320,
    rel_thresh_db: float = -25.0,
) -> float:
    """Compute frame-level voice activity Timing F1 between estimated and reference waveforms."""
    n_frames = min(len(est), len(target)) // frame_samples
    if n_frames == 0:
        return 0.0
    est_f = est[: n_frames * frame_samples].reshape(n_frames, frame_samples)
    tgt_f = target[: n_frames * frame_samples].reshape(n_frames, frame_samples)

    est_e = np.mean(est_f**2, axis=1) + EPS
    tgt_e = np.mean(tgt_f**2, axis=1) + EPS
    ref_peak = max(float(np.max(tgt_e)), EPS)
    thresh = ref_peak * (10.0 ** (rel_thresh_db / 10.0))

    pred_act = est_e >= thresh
    true_act = tgt_e >= thresh
    tp = int(np.sum(pred_act & true_act))
    fp = int(np.sum(pred_act & ~true_act))
    fn = int(np.sum(~pred_act & true_act))
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else 1.0


def _normalize_text(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", "", text.lower(), flags=re.UNICODE)
    return [tok for tok in cleaned.split() if tok]


def compute_word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Levenshtein Word Error Rate (WER) as a ratio (0.0 = exact match)."""
    ref = _normalize_text(reference)
    hyp = _normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return float(prev[-1]) / float(len(ref))
