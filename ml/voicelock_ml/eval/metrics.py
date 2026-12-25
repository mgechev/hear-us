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


def compute_sisdr_breakdown(
    est: np.ndarray,
    target: np.ndarray,
    mixture: np.ndarray,
) -> tuple[float, float, float]:
    """Return (input_sisdr_db, output_sisdr_db, sisdri_db) for a single waveform."""
    est_t = torch.from_numpy(est.astype(np.float32)).unsqueeze(0)
    tgt_t = torch.from_numpy(target.astype(np.float32)).unsqueeze(0)
    mix_t = torch.from_numpy(mixture.astype(np.float32)).unsqueeze(0)
    in_db = float(si_sdr(mix_t, tgt_t).item())
    out_db = float(si_sdr(est_t, tgt_t).item())
    return in_db, out_db, out_db - in_db


def compute_sisdr_improvement(est: np.ndarray, target: np.ndarray, mixture: np.ndarray) -> float:
    """Compute SI-SDR improvement (SI-SDRi in dB) of estimate over unprocessed mixture."""
    _, _, imp_db = compute_sisdr_breakdown(est, target, mixture)
    return imp_db


def compute_rms_ratio(est: np.ndarray, target: np.ndarray) -> float:
    """Return est_rms / target_rms to detect scale/amplitude collapse."""
    est_rms = float(np.sqrt(np.mean(np.square(est, dtype=np.float64)) + EPS))
    tgt_rms = float(np.sqrt(np.mean(np.square(target, dtype=np.float64)) + EPS))
    return est_rms / max(tgt_rms, 1e-6)


def compute_high_freq_ratio(
    est: np.ndarray,
    target: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    cutoff_hz: float = 3400.0,
) -> float:
    """Return ratio of high-frequency (>cutoff_hz) energy fraction in est vs target."""
    if len(est) < 32 or len(target) < 32:
        return 1.0
    n = min(len(est), len(target))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    hi_mask = freqs >= cutoff_hz
    est_p = np.abs(np.fft.rfft(est[:n].astype(np.float64))) ** 2
    tgt_p = np.abs(np.fft.rfft(target[:n].astype(np.float64))) ** 2
    est_frac = float(est_p[hi_mask].sum() / (est_p.sum() + EPS))
    tgt_frac = float(tgt_p[hi_mask].sum() / (tgt_p.sum() + EPS))
    return est_frac / max(tgt_frac, 1e-6)


def check_intelligibility_gate(summary: dict) -> dict[str, bool]:
    """Evaluate human-intelligibility pass/fail gates beyond relative SI-SDRi."""
    out_sdr = summary.get("output_sisdr_db")
    pesq_wb = summary.get("pesq_wb")
    estoi = summary.get("estoi")
    wer_pct = summary.get("whisper_wer_pct")
    rms_med = summary.get("rms_ratio_median")
    checks = {
        "abs_sisdr_ok": out_sdr is not None and float(out_sdr) >= 10.0,
        "pesq_ok": pesq_wb is not None and float(pesq_wb) >= 2.2,
        "estoi_ok": estoi is not None and float(estoi) >= 0.72,
        "wer_ok": wer_pct is None or float(wer_pct) <= 25.0,
        "rms_ok": rms_med is not None and 0.65 <= float(rms_med) <= 1.35,
    }
    checks["passed"] = all(checks.values())
    return checks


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
