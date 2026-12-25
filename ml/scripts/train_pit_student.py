"""Train VoiceLock-PIT-Student: 2-speaker PIT Denoising & Dereverberation Separator (EN + BG)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.augment import (
    apply_gain_and_soft_clip,
    apply_mic_eq_coloration,
    convolve_rir,
    fit_or_crop,
    mix_at_snr,
    normalize_peak,
)
from voicelock_ml.data.manifest import Utterance, load_manifest
from voicelock_ml.data.mixer import load_audio_mono
from voicelock_ml.losses.mr_stft import MultiResolutionComplexSTFTLoss
from voicelock_ml.losses.sisdr import si_sdr, si_sdr_loss, snr_loss
from voicelock_ml.models.pit_student import PITStudentConfig, VoiceLockPITStudent


class DynamicPITDataset(Dataset):
    """Infinite speaker-disjoint 2-speaker & 1-speaker noisy+reverb PIT dataset (EN + BG)."""

    def __init__(
        self,
        utterances: list[Utterance],
        noise_paths: list[str],
        rir_paths: list[str],
        epoch_size: int = 8000,
        mix_sec: float = 3.0,
        noisy: bool = True,
        single_spk_prob: float = 0.15,
        base_seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        self._by_lang: dict[str, dict[str, list[Utterance]]] = {}
        for u in utterances:
            self._by_lang.setdefault(u.language, {}).setdefault(u.speaker_id, []).append(u)
        self._langs = sorted(self._by_lang.keys())
        self._noises = noise_paths
        self._rirs = rir_paths
        self._epoch_size = epoch_size
        self._mix_len = int(round(mix_sec * SAMPLE_RATE))
        self._noisy = noisy
        self._single_prob = single_spk_prob
        self._base_seed = base_seed
        self._deterministic = deterministic
        self._epoch = torch.zeros(1, dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        self._epoch[0] = int(epoch)

    def __len__(self) -> int:
        return self._epoch_size

    def _safe_load(self, paths: list[str], rng: np.random.Generator) -> np.ndarray | None:
        if not paths:
            return None
        for _ in range(5):
            p = paths[int(rng.integers(0, len(paths)))]
            try:
                wav = load_audio_mono(p, SAMPLE_RATE)
                if len(wav) > 0:
                    return wav
            except Exception:
                continue
        return None

    def _pick_pair(self, rng: np.random.Generator) -> tuple[Utterance, Utterance]:
        r = float(rng.random())
        if "en" in self._by_lang and "bg" in self._by_lang:
            if r < 0.60:
                pool = self._by_lang["en"]
                s1, s2 = rng.choice(list(pool.keys()), size=2, replace=False)
                u1 = pool[s1][int(rng.integers(0, len(pool[s1])))]
                u2 = pool[s2][int(rng.integers(0, len(pool[s2])))]
                return u1, u2
            if r < 0.90:
                pool = self._by_lang["bg"]
                s1, s2 = rng.choice(list(pool.keys()), size=2, replace=False)
                u1 = pool[s1][int(rng.integers(0, len(pool[s1])))]
                u2 = pool[s2][int(rng.integers(0, len(pool[s2])))]
                return u1, u2
            en_p, bg_p = self._by_lang["en"], self._by_lang["bg"]
            s1 = list(en_p.keys())[int(rng.integers(0, len(en_p)))]
            s2 = list(bg_p.keys())[int(rng.integers(0, len(bg_p)))]
            return en_p[s1][int(rng.integers(0, len(en_p[s1])))], bg_p[s2][int(rng.integers(0, len(bg_p[s2])))]
        pool = self._by_lang[self._langs[0]]
        s1, s2 = rng.choice(list(pool.keys()), size=2, replace=False)
        return pool[s1][int(rng.integers(0, len(pool[s1])))], pool[s2][int(rng.integers(0, len(pool[s2])))]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        seed = self._base_seed + index if self._deterministic else (
            self._base_seed + int(self._epoch[0].item()) * 1_000_003 + index
        )
        rng = np.random.default_rng(seed)
        u1, u2 = self._pick_pair(rng)

        w1 = normalize_peak(fit_or_crop(load_audio_mono(u1.audio_path, SAMPLE_RATE), self._mix_len, rng), 0.7)
        is_single = self._noisy and float(rng.random()) < self._single_prob
        if is_single:
            w2 = np.zeros(self._mix_len, dtype=np.float32)
        else:
            w2 = normalize_peak(fit_or_crop(load_audio_mono(u2.audio_path, SAMPLE_RATE), self._mix_len, rng), 0.7)
            sir_db = float(rng.uniform(-5.0, 5.0))
            p1 = float(np.mean(w1**2)) + 1e-8
            p2 = float(np.mean(w2**2)) + 1e-8
            w2 = w2 * float(np.sqrt(p1 / (p2 * (10.0 ** (sir_db / 10.0)))))

        tgt1, tgt2 = w1.copy(), w2.copy()
        mix1, mix2 = w1.copy(), w2.copy()

        if self._noisy and self._rirs and float(rng.random()) < 0.75:
            rir1 = self._safe_load(self._rirs, rng)
            if rir1 is not None:
                mix1, tgt1 = convolve_rir(w1, rir1)
            if not is_single:
                rir2 = self._safe_load(self._rirs, rng)
                if rir2 is not None:
                    mix2, tgt2 = convolve_rir(w2, rir2)

        mix = mix1 + mix2
        if self._noisy and self._noises and float(rng.random()) < 0.90:
            noise = self._safe_load(self._noises, rng)
            if noise is not None:
                noise_fit = fit_or_crop(noise, self._mix_len, rng)
                mix, _ = mix_at_snr(mix, noise_fit, float(rng.uniform(-3.0, 15.0)))

        peak = max(float(np.max(np.abs(mix))), 1e-6)
        gain = float(rng.uniform(0.35, 0.95)) / peak
        mix = np.tanh(mix * gain * 1.05).astype(np.float32) / 1.05
        tgt1 = (tgt1 * gain).astype(np.float32)
        tgt2 = (tgt2 * gain).astype(np.float32)

        return {
            "mixture": torch.from_numpy(mix),
            "sources": torch.from_numpy(np.stack([tgt1, tgt2], axis=0)),  # [2, L]
            "is_single": torch.tensor(1.0 if is_single else 0.0, dtype=torch.float32),
        }


def _pit_loss(
    est: torch.Tensor,
    ref: torch.Tensor,
    is_single: torch.Tensor,
    mr_stft: MultiResolutionComplexSTFTLoss,
) -> torch.Tensor:
    """Scale-calibrated 2-speaker PIT loss (0.5*SI-SDR + 0.5*SNR + 1.5*MR-STFT) with 1-spk silence handling."""
    def _pair_cost(e: torch.Tensor, r: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        sdr = 0.5 * si_sdr_loss(e, r) + 0.5 * snr_loss(e, r) + 1.5 * mr_stft(e, r)
        # For silent 2nd slot (1-spk mode), suppress energy cleanly below -30 dB
        sil = 10.0 * torch.log10(e.float().pow(2).mean(dim=-1) + 1e-6).clamp(min=-35.0) + 35.0
        return active * sdr + (1.0 - active) * (0.25 * sil)

    ones = torch.ones_like(is_single)
    act2 = 1.0 - is_single
    # Perm 0: (est0->ref0, est1->ref1); Perm 1: (est0->ref1, est1->ref0)
    p0 = _pair_cost(est[:, 0], ref[:, 0], ones) + _pair_cost(est[:, 1], ref[:, 1], act2)
    p1 = _pair_cost(est[:, 0], ref[:, 1], act2) + _pair_cost(est[:, 1], ref[:, 0], ones)
    return torch.minimum(p0, p1).mean()


@torch.no_grad()
def _validate_pit(model: VoiceLockPITStudent, loader: DataLoader, device: torch.device, use_bf16: bool) -> float:
    model.eval()
    imps: list[float] = []
    for batch in loader:
        mix = batch["mixture"].to(device, non_blocking=True)
        src = batch["sources"].to(device, non_blocking=True)
        two_spk = batch["is_single"].to(device) < 0.5
        if not two_spk.any():
            continue
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            est = model(mix[two_spk])
        s = src[two_spk]
        m = mix[two_spk]
        in0 = si_sdr(m, s[:, 0])
        in1 = si_sdr(m, s[:, 1])
        imp_p0 = 0.5 * ((si_sdr(est[:, 0], s[:, 0]) - in0) + (si_sdr(est[:, 1], s[:, 1]) - in1))
        imp_p1 = 0.5 * ((si_sdr(est[:, 0], s[:, 1]) - in1) + (si_sdr(est[:, 1], s[:, 0]) - in0))
        imps.extend(torch.maximum(imp_p0, imp_p1).cpu().tolist())
    return sum(imps) / max(1, len(imps))


def _cosine_lr(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _clean_sd(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoiceLock-PIT-Student 2-speaker denoising separator.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--high-res-bands", action="store_true")
    parser.add_argument("--streaming-aug", action="store_true", help="Randomly crop 35% of batches to 1.28-1.6s streaming windows")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--clean-warmup-epochs", type=int, default=8)
    parser.add_argument("--train-samples-per-epoch", type=int, default=8000)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--mix-sec", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=420.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    cfg = PITStudentConfig(
        emb_dim=args.emb_dim,
        num_blocks=args.num_blocks,
        ffn_dim=args.ffn_dim,
        use_high_res_bands=args.high_res_bands,
    )
    model = VoiceLockPITStudent(cfg).to(device)
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        src_sd = ckpt["model"]
        dst_sd = model.state_dict()
        matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        res = model.load_state_dict(matched, strict=False)
        # Near-zero init output projections of any newly added deeper blocks so warm-start starts near identity
        for b_idx in range(cfg.num_blocks):
            if f"blocks.{b_idx}.freq_block.proj.weight" not in matched:
                nn.init.normal_(model.blocks[b_idx].freq_block.proj.weight, std=0.01)
                nn.init.normal_(model.blocks[b_idx].freq_block.ffn.out_proj.weight, std=0.01)
                nn.init.normal_(model.blocks[b_idx].time_block.proj.weight, std=0.01)
                nn.init.normal_(model.blocks[b_idx].time_block.ffn.out_proj.weight, std=0.01)
        print(
            f"[resume] Warm-started {len(matched)}/{len(dst_sd)} tensors from {args.resume} "
            f"(missing={len(res.missing_keys)})",
            flush=True,
        )
    if args.compile and device.type == "cuda":
        model.blocks = nn.ModuleList([torch.compile(b) for b in model.blocks])
        print("[compile] Compiled VoiceLockPITStudent blocks", flush=True)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[pit-student] params={n_p/1e6:.2f}M blocks={cfg.num_blocks} emb={cfg.emb_dim} high_res={cfg.use_high_res_bands}", flush=True)

    aux = json.loads(args.aux_paths.read_text(encoding="utf-8"))
    train_utts = load_manifest(args.train_manifest)
    val_utts = load_manifest(args.val_manifest)

    def _make_loaders(noisy: bool) -> tuple[DynamicPITDataset, DataLoader, DataLoader]:
        tr_ds = DynamicPITDataset(
            train_utts, aux["noises"]["train"], aux["rirs"]["train"],
            epoch_size=args.train_samples_per_epoch, mix_sec=args.mix_sec, noisy=noisy, base_seed=args.seed,
        )
        va_ds = DynamicPITDataset(
            val_utts, aux["noises"]["val"], aux["rirs"]["val"],
            epoch_size=args.val_samples, mix_sec=args.mix_sec, noisy=noisy,
            single_spk_prob=0.0, base_seed=args.seed + 777, deterministic=True,
        )
        tr_ld = DataLoader(
            tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
            pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0),
            prefetch_factor=4 if args.num_workers > 0 else None,
        )
        va_ld = DataLoader(
            va_ds, batch_size=args.batch_size, shuffle=False, num_workers=max(1, args.num_workers // 2),
            pin_memory=True, persistent_workers=(args.num_workers > 0),
        )
        return tr_ds, tr_ld, va_ld

    train_ds, train_loader, val_loader = _make_loaders(noisy=(args.clean_warmup_epochs == 0))
    mr_stft = MultiResolutionComplexSTFTLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * max(1, len(train_loader) // args.grad_accum)
    warmup_steps = max(300, int(0.03 * total_steps))
    crop_rng = np.random.default_rng(args.seed + 1337)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    step = 0
    best_sisdri = -1e9

    with (args.out_dir / "pit_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "step", "train_loss", "val_pit_sisdri_db", "elapsed_min"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            if args.clean_warmup_epochs > 0 and epoch == args.clean_warmup_epochs + 1:
                print(f"[curriculum] Switching PIT clean warmup -> full noisy+reverb+1spk at epoch {epoch}", flush=True)
                train_ds, train_loader, val_loader = _make_loaders(noisy=True)
                best_sisdri = -1e9
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running, n_b = 0.0, 0
            for b_idx, batch in enumerate(train_loader, start=1):
                mix = batch["mixture"].to(device, non_blocking=True)
                src = batch["sources"].to(device, non_blocking=True)
                is_s = batch["is_single"].to(device, non_blocking=True)
                if args.streaming_aug and float(crop_rng.random()) < 0.35:
                    win_len = 25_600  # Exact 1.60s STREAM_WINDOW_SAMPLES (only 2 shapes for torch.compile!)
                    if mix.shape[-1] > win_len:
                        start = int(crop_rng.integers(0, mix.shape[-1] - win_len + 1))
                        mix = mix[:, start : start + win_len]
                        src = src[:, :, start : start + win_len]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    est = model(mix)
                    loss = _pit_loss(est, src, is_s, mr_stft)
                    loss_scaled = loss / float(args.grad_accum)
                loss_scaled.backward()
                running += float(loss.detach().item())
                n_b += 1
                if b_idx % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    lr = _cosine_lr(step, total_steps, warmup_steps, args.lr)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                    break

            val_sdr = _validate_pit(model, val_loader, device, use_bf16)
            elapsed_min = (time.monotonic() - t0) / 60.0
            avg_loss = running / max(1, n_b)
            print(
                f"[pit-student] ep {epoch:03d}/{args.epochs} | loss={avg_loss:.3f} "
                f"| val_PIT_SI-SDRi={val_sdr:+.2f} dB | {elapsed_min:.1f}m",
                flush=True,
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "step": step,
                    "train_loss": round(avg_loss, 4),
                    "val_pit_sisdri_db": round(val_sdr, 3),
                    "elapsed_min": round(elapsed_min, 2),
                }
            )
            handle.flush()
            payload = {"model": _clean_sd(model), "config": cfg, "best_sisdri_db": best_sisdri, "arch": "pit_student"}
            torch.save(payload, args.out_dir / "pit_last.pt")
            if val_sdr > best_sisdri:
                best_sisdri = val_sdr
                payload["best_sisdri_db"] = best_sisdri
                torch.save(payload, args.out_dir / "pit_best.pt")
            if elapsed_min >= args.max_minutes:
                print(f"[budget-guard] Reached max_minutes={args.max_minutes}; stopping cleanly.", flush=True)
                break

    print(f"PIT_DONE best_val_sisdri={best_sisdri:+.2f} dB", flush=True)


if __name__ == "__main__":
    main()
