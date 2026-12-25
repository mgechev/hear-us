"""Train VoiceLock-PIT-Student with perceptual, anti-collapse, and streaming-ready losses."""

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

from voicelock_ml.config import SAMPLE_RATE, STREAM_WINDOW_SAMPLES
from voicelock_ml.data.augment import convolve_rir, fit_or_crop, mix_at_snr, normalize_peak
from voicelock_ml.data.manifest import Utterance, load_manifest
from voicelock_ml.data.mixer import load_audio_mono
from voicelock_ml.eval.metrics import compute_estoi, compute_pesq, compute_rms_ratio
from voicelock_ml.losses.perceptual_pit import (
    FrozenWavLMPerceptualLoss,
    PerceptualPITLoss,
    PerceptualPITWeights,
)
from voicelock_ml.losses.sisdr import si_sdr
from voicelock_ml.models.pit_student import PITStudentConfig, VoiceLockPITStudent

VAL_PERCEPTUAL_CAP = 32
SOFT_CLIP_PROB = 0.05


class DynamicPITDataset(Dataset):
    """Speaker-disjoint 2-speaker & 1-speaker realistic+hard noisy+reverb PIT dataset (EN + BG)."""

    def __init__(
        self,
        utterances: list[Utterance],
        noise_paths: list[str],
        rir_paths: list[str],
        epoch_size: int = 8000,
        mix_sec: float = 3.0,
        noisy: bool = True,
        single_spk_prob: float = 0.05,
        rir_prob: float = 0.60,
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
        self._rir_prob = rir_prob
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
            elif r < 0.90:
                pool = self._by_lang["bg"]
            else:
                en_p, bg_p = self._by_lang["en"], self._by_lang["bg"]
                s1 = list(en_p.keys())[int(rng.integers(0, len(en_p)))]
                s2 = list(bg_p.keys())[int(rng.integers(0, len(bg_p)))]
                return (
                    en_p[s1][int(rng.integers(0, len(en_p[s1])))],
                    bg_p[s2][int(rng.integers(0, len(bg_p[s2])))],
                )
            s1, s2 = rng.choice(list(pool.keys()), size=2, replace=False)
            return (
                pool[s1][int(rng.integers(0, len(pool[s1])))],
                pool[s2][int(rng.integers(0, len(pool[s2])))],
            )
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
            sir_db = float(rng.uniform(-4.0, 4.0))
            p1, p2 = float(np.mean(w1**2)) + 1e-8, float(np.mean(w2**2)) + 1e-8
            w2 = w2 * float(np.sqrt(p1 / (p2 * (10.0 ** (sir_db / 10.0)))))

        tgt1, tgt2 = w1.copy(), w2.copy()
        mix1, mix2 = w1.copy(), w2.copy()

        if self._noisy and self._rirs and float(rng.random()) < self._rir_prob:
            rir1 = self._safe_load(self._rirs, rng)
            if rir1 is not None:
                mix1, tgt1 = convolve_rir(w1, rir1)
            if not is_single:
                rir2 = self._safe_load(self._rirs, rng)
                if rir2 is not None:
                    mix2, tgt2 = convolve_rir(w2, rir2)

        mix = mix1 + mix2
        if self._noisy and self._noises and float(rng.random()) < 0.85:
            noise = self._safe_load(self._noises, rng)
            if noise is not None:
                noise_fit = fit_or_crop(noise, self._mix_len, rng)
                # 75% realistic hearing-aid SNR (0..18 dB), 25% hard stress (-3..0 dB)
                snr_db = float(rng.uniform(0.0, 18.0)) if rng.random() < 0.75 else float(rng.uniform(-3.0, 0.0))
                mix, _ = mix_at_snr(mix, noise_fit, snr_db)

        peak = max(float(np.max(np.abs(mix))), float(np.max(np.abs(tgt1))), float(np.max(np.abs(tgt2))), 1e-6)
        gain = float(rng.uniform(0.40, 0.92)) / peak
        mix = (mix * gain).astype(np.float32)
        if float(rng.random()) < SOFT_CLIP_PROB:
            mix = (0.95 * np.tanh(mix / 0.95)).astype(np.float32)
        tgt1 = (tgt1 * gain).astype(np.float32)
        tgt2 = (tgt2 * gain).astype(np.float32)

        return {
            "mixture": torch.from_numpy(mix),
            "sources": torch.from_numpy(np.stack([tgt1, tgt2], axis=0)),
            "is_single": torch.tensor(1.0 if is_single else 0.0, dtype=torch.float32),
        }


def _apply_streaming_aug(
    mix: torch.Tensor,
    src: torch.Tensor,
    crop_rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop 25% to full 1.6s streaming windows and 10% to left-zero-padded startup windows."""
    r = float(crop_rng.random())
    win_len = STREAM_WINDOW_SAMPLES
    if r >= 0.35 or mix.shape[-1] <= win_len:
        return mix, src
    start = int(crop_rng.integers(0, mix.shape[-1] - win_len + 1))
    mix_c = mix[:, start : start + win_len]
    src_c = src[:, :, start : start + win_len]
    if r < 0.10:
        # Simulate left-padded streaming ring buffer during first 0.32..1.28s of audio
        active_len = int(crop_rng.choice([5_120, 10_240, 15_360, 20_480]))
        pad_len = win_len - active_len
        mix_c = mix_c.clone()
        src_c = src_c.clone()
        mix_c[:, :pad_len] = 0.0
        src_c[:, :, :pad_len] = 0.0
    return mix_c, src_c


@torch.no_grad()
def _validate_pit(
    model: VoiceLockPITStudent,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    """Evaluate validation absolute SI-SDR, SI-SDRi, PESQ, ESTOI, RMS ratio, and composite score."""
    model.eval()
    out_sdrs, imps, pesqs, estois, rms_ratios = [], [], [], [], []
    for batch in loader:
        mix = batch["mixture"].to(device, non_blocking=True)
        src = batch["sources"].to(device, non_blocking=True)
        two_spk = batch["is_single"].to(device) < 0.5
        if not two_spk.any():
            continue
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            est = model(mix[two_spk])
        s, m = src[two_spk], mix[two_spk]
        in0, in1 = si_sdr(m, s[:, 0]), si_sdr(m, s[:, 1])
        out_p0 = 0.5 * (si_sdr(est[:, 0], s[:, 0]) + si_sdr(est[:, 1], s[:, 1]))
        out_p1 = 0.5 * (si_sdr(est[:, 0], s[:, 1]) + si_sdr(est[:, 1], s[:, 0]))
        imp_p0 = 0.5 * ((si_sdr(est[:, 0], s[:, 0]) - in0) + (si_sdr(est[:, 1], s[:, 1]) - in1))
        imp_p1 = 0.5 * ((si_sdr(est[:, 0], s[:, 1]) - in1) + (si_sdr(est[:, 1], s[:, 0]) - in0))
        swap = out_p1 > out_p0
        out_sdrs.extend(torch.maximum(out_p0, out_p1).cpu().tolist())
        imps.extend(torch.maximum(imp_p0, imp_p1).cpu().tolist())

        e0 = torch.where(swap.view(-1, 1), est[:, 1], est[:, 0]).float().cpu().numpy()
        r0 = s[:, 0].float().cpu().numpy()
        for i in range(e0.shape[0]):
            rms_ratios.append(compute_rms_ratio(e0[i], r0[i]))
            if len(pesqs) < VAL_PERCEPTUAL_CAP:
                p = compute_pesq(e0[i], r0[i], SAMPLE_RATE)
                e = compute_estoi(e0[i], r0[i], SAMPLE_RATE)
                if p is not None:
                    pesqs.append(p)
                if e is not None:
                    estois.append(e)

    mean_out = float(np.mean(out_sdrs)) if out_sdrs else -10.0
    mean_imp = float(np.mean(imps)) if imps else 0.0
    mean_pesq = float(np.mean(pesqs)) if pesqs else 1.0
    mean_estoi = float(np.mean(estois)) if estois else 0.0
    med_rms = float(np.median(rms_ratios)) if rms_ratios else 1.0
    rms_pen = abs(math.log(max(med_rms, 1e-3)))
    score = mean_out + 6.0 * mean_pesq + 10.0 * mean_estoi - 3.0 * rms_pen
    return {
        "out_sdr_db": mean_out,
        "sisdri_db": mean_imp,
        "pesq_wb": mean_pesq,
        "estoi": mean_estoi,
        "rms_ratio_med": med_rms,
        "intelligibility_score": score,
    }


def _cosine_lr(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _clean_sd(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}


def _load_warm_start(model: VoiceLockPITStudent, cfg: PITStudentConfig, resume_path: Path) -> None:
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    src_sd, dst_sd = ckpt["model"], model.state_dict()
    matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
    res = model.load_state_dict(matched, strict=False)
    for b_idx in range(cfg.num_blocks):
        if f"blocks.{b_idx}.freq_block.proj.weight" not in matched:
            nn.init.normal_(model.blocks[b_idx].freq_block.proj.weight, std=0.01)
            nn.init.normal_(model.blocks[b_idx].freq_block.ffn.out_proj.weight, std=0.01)
            nn.init.normal_(model.blocks[b_idx].time_block.proj.weight, std=0.01)
            nn.init.normal_(model.blocks[b_idx].time_block.ffn.out_proj.weight, std=0.01)
    print(f"[resume] Warm-started {len(matched)}/{len(dst_sd)} tensors from {resume_path} (missing={len(res.missing_keys)})", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train perceptual anti-collapse VoiceLock-PIT-Student.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--high-res-bands", action="store_true")
    parser.add_argument("--streaming-aug", action="store_true")
    parser.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    parser.add_argument("--wavlm-weight", type=float, default=2.5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--clean-warmup-epochs", type=int, default=0)
    parser.add_argument("--train-samples-per-epoch", type=int, default=8000)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--mix-sec", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    cfg = PITStudentConfig(
        emb_dim=args.emb_dim, num_blocks=args.num_blocks,
        ffn_dim=args.ffn_dim, use_high_res_bands=args.high_res_bands,
    )
    model = VoiceLockPITStudent(cfg).to(device)
    if args.resume and args.resume.exists():
        _load_warm_start(model, cfg, args.resume)
    if args.compile and device.type == "cuda":
        model.blocks = nn.ModuleList([torch.compile(b) for b in model.blocks])
        print("[compile] Compiled VoiceLockPITStudent blocks", flush=True)

    wavlm_loss = None
    if args.wavlm_weight > 0.0 and args.wavlm_model and args.wavlm_model.lower() != "none":
        wavlm_loss = FrozenWavLMPerceptualLoss(args.wavlm_model).to(device)
        print(f"[perceptual] Enabled frozen WavLM loss: {args.wavlm_model} (w={args.wavlm_weight})", flush=True)
    criterion = PerceptualPITLoss(PerceptualPITWeights(wavlm=args.wavlm_weight), wavlm_loss=wavlm_loss).to(device)

    aux = json.loads(args.aux_paths.read_text(encoding="utf-8"))
    train_utts, val_utts = load_manifest(args.train_manifest), load_manifest(args.val_manifest)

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
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * max(1, len(train_loader) // args.grad_accum)
    warmup_steps = max(200, int(0.04 * total_steps))
    crop_rng = np.random.default_rng(args.seed + 1337)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0, step, best_score = time.monotonic(), 0, -1e9
    fields = ["epoch", "step", "train_loss", "val_out_sdr_db", "val_sisdri_db", "val_pesq", "val_estoi", "val_rms_ratio", "val_score", "elapsed_min"]

    with (args.out_dir / "pit_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            if args.clean_warmup_epochs > 0 and epoch == args.clean_warmup_epochs + 1:
                train_ds, train_loader, val_loader = _make_loaders(noisy=True)
                best_score = -1e9
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running, n_b = 0.0, 0
            for b_idx, batch in enumerate(train_loader, start=1):
                mix = batch["mixture"].to(device, non_blocking=True)
                src = batch["sources"].to(device, non_blocking=True)
                is_s = batch["is_single"].to(device, non_blocking=True)
                if args.streaming_aug:
                    mix, src = _apply_streaming_aug(mix, src, crop_rng)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    est = model(mix)
                    loss = criterion(est, src, is_s)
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

            val = _validate_pit(model, val_loader, device, use_bf16)
            elapsed_min = (time.monotonic() - t0) / 60.0
            avg_loss = running / max(1, n_b)
            print(
                f"[pit-perceptual] ep {epoch:03d}/{args.epochs} | loss={avg_loss:.3f} "
                f"| outSDR={val['out_sdr_db']:+.2f} dB (imp={val['sisdri_db']:+.2f}) "
                f"| PESQ={val['pesq_wb']:.2f} ESTOI={val['estoi']:.3f} rms={val['rms_ratio_med']:.2f} "
                f"| score={val['intelligibility_score']:+.2f} | {elapsed_min:.1f}m",
                flush=True,
            )
            writer.writerow({
                "epoch": epoch, "step": step, "train_loss": round(avg_loss, 4),
                "val_out_sdr_db": round(val["out_sdr_db"], 3), "val_sisdri_db": round(val["sisdri_db"], 3),
                "val_pesq": round(val["pesq_wb"], 3), "val_estoi": round(val["estoi"], 4),
                "val_rms_ratio": round(val["rms_ratio_med"], 3), "val_score": round(val["intelligibility_score"], 3),
                "elapsed_min": round(elapsed_min, 2),
            })
            handle.flush()
            payload = {"model": _clean_sd(model), "config": cfg, "best_val": val, "arch": "pit_student"}
            torch.save(payload, args.out_dir / "pit_last.pt")
            if val["intelligibility_score"] > best_score:
                best_score = val["intelligibility_score"]
                torch.save(payload, args.out_dir / "pit_best.pt")
            if elapsed_min >= args.max_minutes:
                print(f"[budget-guard] Reached max_minutes={args.max_minutes}; stopping cleanly.", flush=True)
                break

    print(f"PIT_DONE best_intelligibility_score={best_score:+.2f}", flush=True)


if __name__ == "__main__":
    main()
