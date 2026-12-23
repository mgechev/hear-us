"""Mandatory 16-mixture overfit pre-flight sanity check (CPU / MPS / CUDA)."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from voicelock_ml.config import StudentConfig, TeacherConfig
from voicelock_ml.losses.composite import LossWeights, VoiceLockTeacherLoss
from voicelock_ml.losses.sisdr import si_sdr
from voicelock_ml.models.student import VoiceLockStudent
from voicelock_ml.models.teacher import VoiceLockTeacher


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _synthesize_harmonic_voice(
    f0_hz: float, length: int, rng: np.random.Generator, sample_rate: int = 16_000
) -> np.ndarray:
    """Create distinct voiced harmonic speech-like tone with amplitude modulation."""
    t = np.arange(length, dtype=np.float32) / float(sample_rate)
    vibrato = 1.0 + 0.03 * np.sin(2.0 * np.pi * rng.uniform(3.0, 6.0) * t)
    phase = 2.0 * np.pi * np.cumsum(f0_hz * vibrato) / float(sample_rate)
    sig = np.zeros(length, dtype=np.float32)
    for k in range(1, 9):
        amp = (1.0 / (k**0.85)) * rng.uniform(0.6, 1.4)
        sig += amp * np.sin(k * phase + rng.uniform(0.0, 2.0 * np.pi))
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(2.0, 5.0) * t + rng.uniform(0, 6.28))
    sig = sig * env
    return (sig / (np.max(np.abs(sig)) + 1e-6) * 0.45).astype(np.float32)


def make_synthetic_16_batch(mix_len: int = 16_000, enroll_len: int = 16_000) -> dict[str, torch.Tensor]:
    """Build 16 deterministic 2-speaker mixtures with distinct fundamental frequencies."""
    rng = np.random.default_rng(1234)
    n_items = 16
    mixtures, targets, residuals = [], [], []
    pos_enrolls, neg_enrolls, cand_enrolls, cand_labels = [], [], [], []
    f0_pool = np.linspace(95.0, 340.0, 24)

    for _ in range(n_items):
        idx = rng.choice(len(f0_pool), size=4, replace=False)
        s_tgt = _synthesize_harmonic_voice(float(f0_pool[idx[0]]), mix_len, rng)
        s_int = _synthesize_harmonic_voice(float(f0_pool[idx[1]]), mix_len, rng)
        e_tgt = _synthesize_harmonic_voice(float(f0_pool[idx[0]]), enroll_len, rng)
        e_int = _synthesize_harmonic_voice(float(f0_pool[idx[1]]), enroll_len, rng)
        e_abs1 = _synthesize_harmonic_voice(float(f0_pool[idx[2]]), enroll_len, rng)
        e_abs2 = _synthesize_harmonic_voice(float(f0_pool[idx[3]]), enroll_len, rng)

        mixtures.append(s_tgt + s_int)
        targets.append(s_tgt)
        residuals.append(s_int)
        pos_enrolls.append(e_tgt[None, :])
        neg_enrolls.append(e_int[None, :])
        cand_enrolls.append(np.stack([e_tgt, e_int, e_abs1, e_abs2], axis=0))
        cand_labels.append(np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32))

    return {
        "mixture": torch.from_numpy(np.stack(mixtures)),
        "target": torch.from_numpy(np.stack(targets)),
        "residual": torch.from_numpy(np.stack(residuals)),
        "pos_enrolls": torch.from_numpy(np.stack(pos_enrolls)),
        "pos_mask": torch.ones((n_items, 1), dtype=torch.float32),
        "neg_enrolls": torch.from_numpy(np.stack(neg_enrolls)),
        "neg_mask": torch.ones((n_items, 1), dtype=torch.float32),
        "cand_enrolls": torch.from_numpy(np.stack(cand_enrolls)),
        "cand_labels": torch.from_numpy(np.stack(cand_labels)),
        "target_present": torch.ones(n_items, dtype=torch.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="16-mixture overfit sanity check.")
    parser.add_argument("--arch", choices=["teacher", "student"], default="teacher")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--use-wavlm", action="store_true")
    parser.add_argument("--min-sisdri", type=float, default=15.0)
    args = parser.parse_args()

    device = _select_device(args.device)
    if args.arch == "teacher":
        model = VoiceLockTeacher(
            TeacherConfig(use_wavlm=args.use_wavlm, gradient_checkpointing=False, dropout=0.0)
        ).to(device)
    else:
        model = VoiceLockStudent(StudentConfig()).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[sanity] arch={args.arch} device={device} trainable_params={n_params/1e6:.2f}M")

    batch = {k: v.to(device) for k, v in make_synthetic_16_batch().items()}
    in_sisdr = float(si_sdr(batch["mixture"], batch["target"]).mean().item())
    criterion = VoiceLockTeacherLoss(LossWeights(wavlm_perceptual=0.0, speaker_cos=0.2))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4
    )

    t0 = time.perf_counter()
    best_sisdri = -1e9
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        out = model(
            batch["mixture"],
            batch["pos_enrolls"],
            batch["pos_mask"],
            batch["neg_enrolls"],
            batch["neg_mask"],
            batch["cand_enrolls"],
        )
        loss, stats = criterion(out, batch, speaker_encoder=model.speaker_encoder)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        cur_sisdri = float(si_sdr(out.isolated_wav.detach(), batch["target"]).mean().item()) - in_sisdr
        best_sisdri = max(best_sisdri, cur_sisdri)
        if step == 1 or step % 20 == 0 or step == args.steps:
            pres_acc = float(
                ((torch.sigmoid(out.presence_logits.detach()) > 0.5) == (batch["cand_labels"] > 0.5))
                .float()
                .mean()
                .item()
            )
            print(
                f"step {step:03d}/{args.steps} | loss={stats['loss']:.3f} "
                f"| SI-SDRi={cur_sisdri:+.2f} dB | pres_acc={pres_acc*100:.1f}% "
                f"| elapsed={time.perf_counter()-t0:.1f}s"
            )
        if cur_sisdri >= args.min_sisdri + 3.0:
            break

    print(f"[sanity] best SI-SDRi={best_sisdri:+.2f} dB (gate >= +{args.min_sisdri:.1f} dB)")
    if best_sisdri < args.min_sisdri:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
