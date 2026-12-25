"""Behavioral tests for perceptual PIT losses, intelligibility gates, and streaming alignment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from voicelock_ml.eval.metrics import (
    check_intelligibility_gate,
    compute_high_freq_ratio,
    compute_rms_ratio,
    compute_sisdr_breakdown,
)
from voicelock_ml.losses.perceptual_pit import (
    PerceptualPITLoss,
    PerceptualPITWeights,
    PowerLawComplexSTFTLoss,
    log_rms_preservation_loss,
)
from voicelock_ml.models.pit_student import PITStudentConfig, VoiceLockPITStudent


def test_power_law_stft_loss_zero_on_identity_and_emphasizes_high_freq() -> None:
    loss_fn = PowerLawComplexSTFTLoss()
    t = torch.linspace(0.0, 1.0, 16_000)
    clean = (0.3 * torch.sin(2.0 * np.pi * 400.0 * t) + 0.1 * torch.sin(2.0 * np.pi * 4500.0 * t)).unsqueeze(0)

    assert float(loss_fn(clean, clean).item()) < 1e-4

    low_err = clean + 0.05 * torch.sin(2.0 * np.pi * 400.0 * t).unsqueeze(0)
    high_err = clean + 0.05 * torch.sin(2.0 * np.pi * 4500.0 * t).unsqueeze(0)
    assert float(loss_fn(high_err, clean).item()) > float(loss_fn(low_err, clean).item())


def test_log_rms_loss_heavily_penalizes_amplitude_collapse() -> None:
    torch.manual_seed(0)
    target = torch.randn(2, 16_000) * 0.1
    collapsed = target * 0.05

    exact_loss = float(log_rms_preservation_loss(target, target).mean().item())
    collapse_loss = float(log_rms_preservation_loss(collapsed, target).mean().item())
    assert exact_loss < 1e-5
    assert collapse_loss > 2.5


def test_perceptual_pit_loss_backward_on_pit_student() -> None:
    torch.manual_seed(1)
    cfg = PITStudentConfig(emb_dim=32, num_blocks=1, num_heads=4, ffn_dim=64, use_high_res_bands=False)
    model = VoiceLockPITStudent(cfg)
    criterion = PerceptualPITLoss(PerceptualPITWeights(wavlm=0.0))

    mix = torch.randn(2, 16_000)
    src = torch.randn(2, 2, 16_000)
    is_single = torch.tensor([0.0, 1.0])

    est = model(mix)
    loss = criterion(est, src, is_single)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_intelligibility_gate_rejects_high_sisdri_with_poor_clarity_or_collapse() -> None:
    unintelligible = {
        "sisdri_db": 9.8,
        "output_sisdr_db": 0.6,
        "pesq_wb": 1.21,
        "estoi": 0.31,
        "whisper_wer_pct": 100.3,
        "rms_ratio_median": 0.06,
    }
    res_bad = check_intelligibility_gate(unintelligible)
    assert not res_bad["passed"]
    assert not res_bad["abs_sisdr_ok"]
    assert not res_bad["pesq_ok"]
    assert not res_bad["rms_ok"]

    clear = {
        "sisdri_db": 12.5,
        "output_sisdr_db": 13.2,
        "pesq_wb": 2.65,
        "estoi": 0.83,
        "whisper_wer_pct": 12.0,
        "rms_ratio_median": 0.96,
    }
    assert check_intelligibility_gate(clear)["passed"]


def test_metrics_breakdown_rms_and_high_freq_ratios() -> None:
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 1.0, 16_000, dtype=np.float32)
    target = 0.2 * np.sin(2.0 * np.pi * 500.0 * t) + 0.1 * np.sin(2.0 * np.pi * 4500.0 * t)
    mixture = target + 0.4 * rng.standard_normal(16_000).astype(np.float32)
    muffled = 0.2 * np.sin(2.0 * np.pi * 500.0 * t)

    in_db, out_db, imp_db = compute_sisdr_breakdown(target * 0.9, target, mixture)
    assert out_db > in_db and abs((out_db - in_db) - imp_db) < 1e-4
    assert 0.85 < compute_rms_ratio(target * 0.9, target) < 0.95
    assert compute_high_freq_ratio(muffled, target) < 0.1


def test_streaming_stem_alignment_swaps_only_when_correlated() -> None:
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_pit_student import _align_stems_to_previous

    rng = np.random.default_rng(7)
    s0 = rng.standard_normal(25_600).astype(np.float32)
    s1 = rng.standard_normal(25_600).astype(np.float32)
    prev = np.stack([s0, s1], axis=0)
    # Next window shifted by 5120 samples, with stems swapped
    swapped_curr = np.stack([np.roll(s1, -5120), np.roll(s0, -5120)], axis=0)
    aligned = _align_stems_to_previous(swapped_curr, prev, hop_s=5120, overlap=20_480)
    assert np.corrcoef(aligned[0, :20_480], prev[0, 5120:])[0, 1] > 0.99
