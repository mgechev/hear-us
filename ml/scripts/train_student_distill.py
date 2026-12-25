"""Train compact on-device VoiceLockStudent distilled from Apache-2.0 Composite SOTA Teacher."""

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

from voicelock_ml.config import SAMPLE_RATE, StudentConfig
from voicelock_ml.data.dataset import DynamicTSEDataset
from voicelock_ml.data.manifest import load_manifest
from voicelock_ml.data.mixer import DynamicMixtureGenerator, load_audio_mono, stage1_config, stage2_config
from voicelock_ml.losses.composite import LossWeights, VoiceLockTeacherLoss
from voicelock_ml.losses.mr_stft import MultiResolutionComplexSTFTLoss
from voicelock_ml.losses.sisdr import si_sdr, si_sdr_loss, snr_loss
from voicelock_ml.models.student import VoiceLockStudent


class TeacherCacheDataset(Dataset):
    """Loads precomputed Composite SOTA Teacher soft-target waveforms for distillation."""

    def __init__(self, cache_json: Path, mix_sec: float = 3.0, enroll_sec: float = 3.0) -> None:
        self._items: list[dict] = json.loads(cache_json.read_text(encoding="utf-8"))
        self._mix_len = int(round(mix_sec * SAMPLE_RATE))
        self._enr_len = int(round(enroll_sec * SAMPLE_RATE))

    def __len__(self) -> int:
        return len(self._items)

    def _fit(self, wav: np.ndarray, length: int) -> np.ndarray:
        if len(wav) >= length:
            return wav[:length].astype(np.float32)
        out = np.zeros(length, dtype=np.float32)
        out[: len(wav)] = wav
        return out

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rec = self._items[index]
        mix = self._fit(load_audio_mono(rec["mixture"], SAMPLE_RATE), self._mix_len)
        tgt = self._fit(load_audio_mono(rec["target"], SAMPLE_RATE), self._mix_len)
        t_iso = self._fit(load_audio_mono(rec["teacher_iso"], SAMPLE_RATE), self._mix_len)
        t_res = self._fit(load_audio_mono(rec["teacher_res"], SAMPLE_RATE), self._mix_len)

        pos_e = np.zeros((3, self._enr_len), dtype=np.float32)
        pos_e[0] = self._fit(load_audio_mono(rec["pos_enroll"], SAMPLE_RATE), self._enr_len)
        pos_m = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        neg_e = np.zeros((2, self._enr_len), dtype=np.float32)
        neg_m = np.zeros(2, dtype=np.float32)
        if rec.get("neg_enroll"):
            neg_e[0] = self._fit(load_audio_mono(rec["neg_enroll"], SAMPLE_RATE), self._enr_len)
            neg_m[0] = 1.0

        return {
            "mixture": torch.from_numpy(mix),
            "target": torch.from_numpy(tgt),
            "teacher_iso": torch.from_numpy(t_iso),
            "teacher_res": torch.from_numpy(t_res),
            "pos_enrolls": torch.from_numpy(pos_e),
            "pos_mask": torch.from_numpy(pos_m),
            "neg_enrolls": torch.from_numpy(neg_e),
            "neg_mask": torch.from_numpy(neg_m),
        }


def _cosine_lr(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _clean_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}


def _build_dynamic_loaders(
    args: argparse.Namespace, curriculum: str
) -> tuple[DynamicTSEDataset, DataLoader, DataLoader]:
    aux = json.loads(args.aux_paths.read_text(encoding="utf-8"))
    base = stage1_config() if curriculum == "clean" else stage2_config()
    cfg = base.__class__(**{**base.__dict__, "mix_sec": args.mix_sec, "enroll_sec": args.enroll_sec})
    train_ds = DynamicTSEDataset(
        DynamicMixtureGenerator(
            load_manifest(args.train_manifest), aux["noises"]["train"], aux["rirs"]["train"], cfg
        ),
        epoch_size=args.train_samples_per_epoch,
        base_seed=args.seed,
    )
    val_ds = DynamicTSEDataset(
        DynamicMixtureGenerator(
            load_manifest(args.val_manifest), aux["noises"]["val"], aux["rirs"]["val"], cfg
        ),
        epoch_size=args.val_samples,
        base_seed=args.seed + 777,
        deterministic=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )
    return train_ds, train_loader, val_loader


@torch.no_grad()
def _validate(student: VoiceLockStudent, loader: DataLoader, device: torch.device, use_bf16: bool) -> dict[str, float]:
    student.eval()
    sisdris: list[float] = []
    ok, tot = 0.0, 0.0
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = student(
                b["mixture"], b["pos_enrolls"], b["pos_mask"],
                b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
            )
        pres = b["target_present"] > 0.5
        if pres.any():
            imp = si_sdr(out.isolated_wav[pres], b["target"][pres]) - si_sdr(b["mixture"][pres], b["target"][pres])
            sisdris.extend(imp.cpu().tolist())
        if out.presence_logits is not None:
            preds = (torch.sigmoid(out.presence_logits) > 0.5).float()
            ok += float((preds == b["cand_labels"]).float().sum().item())
            tot += float(b["cand_labels"].numel())
    return {"val_sisdri_db": sum(sisdris) / max(1, len(sisdris)), "val_presence_acc": ok / max(1.0, tot)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill Composite SOTA Teacher into VoiceLockStudent.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, required=True)
    parser.add_argument("--kd-cache", type=Path, default=None)
    parser.add_argument("--init-from-teacher", type=Path, default=None)
    parser.add_argument("--pro", action="store_true", help="High-capacity 6-block emb=128 41-band Student-Pro (~15MB FP16, RTF 0.19)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--clean-warmup-epochs", type=int, default=8)
    parser.add_argument("--train-samples-per-epoch", type=int, default=6400)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--mix-sec", type=float, default=3.0)
    parser.add_argument("--enroll-sec", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=260.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    s_cfg = (
        StudentConfig(
            emb_dim=128,
            num_blocks=6,
            ffn_dim=256,
            prompt_frames=24,
            lookahead_frames=None,
            use_pretrained_campp=True,
            use_high_res_bands=True,
            dropout=0.05,
        )
        if args.pro
        else StudentConfig(use_pretrained_campp=True)
    )
    student = VoiceLockStudent(s_cfg).to(device)
    if args.init_from_teacher and args.init_from_teacher.exists():
        ckpt = torch.load(args.init_from_teacher, map_location="cpu", weights_only=False)
        src_sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("wavlm.")}
        res = student.load_state_dict(src_sd, strict=False)
        print(
            f"[warm-start] Loaded {len(src_sd)} tensors from {args.init_from_teacher} "
            f"(missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)})",
            flush=True,
        )
    if args.compile and device.type == "cuda":
        student.blocks = nn.ModuleList([torch.compile(b) for b in student.blocks])
        print("[compile] Compiled VoiceLockStudent blocks", flush=True)
    n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"[student-kd] trainable_params={n_train/1e6:.2f}M blocks={s_cfg.num_blocks} emb={s_cfg.emb_dim} high_res={s_cfg.use_high_res_bands}", flush=True)

    train_ds, train_loader, val_loader = _build_dynamic_loaders(
        args, "clean" if args.clean_warmup_epochs > 0 else "noisy"
    )
    kd_loader = None
    if args.kd_cache and args.kd_cache.exists():
        kd_ds = TeacherCacheDataset(args.kd_cache, mix_sec=args.mix_sec, enroll_sec=args.enroll_sec)
        kd_loader = DataLoader(kd_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
        print(f"[student-kd] Loaded {len(kd_ds)} SOTA Teacher soft-target clips", flush=True)

    crit = VoiceLockTeacherLoss(LossWeights(wavlm_perceptual=0.0)).to(device)
    mr_stft = MultiResolutionComplexSTFTLoss().to(device)
    trainable = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(200, int(0.05 * total_steps))
    kd_iter = iter(kd_loader) if kd_loader is not None else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    step = 0
    best_sisdri = -1e9

    with (args.out_dir / "student_kd_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "step", "train_loss", "val_sisdri_db", "val_presence_acc", "elapsed_min"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            if args.clean_warmup_epochs > 0 and epoch == args.clean_warmup_epochs + 1:
                print(f"[curriculum] Switching Student clean warmup -> noisy + interleaved Teacher KD at epoch {epoch}", flush=True)
                train_ds, train_loader, val_loader = _build_dynamic_loaders(args, "noisy")
                best_sisdri = -1e9
            train_ds.set_epoch(epoch)
            student.train()
            running, n_b = 0.0, 0

            for b_idx, batch in enumerate(train_loader, start=1):
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = student(
                        b["mixture"], b["pos_enrolls"], b["pos_mask"],
                        b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
                    )
                    loss, _ = crit(out, b, speaker_encoder=student.speaker_encoder)
                loss.backward()
                total_loss_val = float(loss.detach().item())

                # Interleave 10% Composite SOTA Teacher soft-target batches with separate backward() to avoid 2x VRAM!
                if kd_loader is not None and epoch > args.clean_warmup_epochs and b_idx % 10 == 0:
                    try:
                        kb = next(kd_iter)  # type: ignore[arg-type]
                    except StopIteration:
                        kd_iter = iter(kd_loader)
                        kb = next(kd_iter)
                    k = {key: val.to(device, non_blocking=True) for key, val in kb.items()}
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        k_out = student(
                            k["mixture"], k["pos_enrolls"], k["pos_mask"],
                            k["neg_enrolls"], k["neg_mask"],
                        )
                        gt_s = (0.85 * si_sdr_loss(k_out.isolated_wav, k["target"]) + 0.15 * snr_loss(k_out.isolated_wav, k["target"])).mean()
                        kd_s = (0.85 * si_sdr_loss(k_out.isolated_wav, k["teacher_iso"]) + 0.15 * snr_loss(k_out.isolated_wav, k["teacher_iso"])).mean()
                        stft_l = 0.5 * mr_stft(k_out.isolated_wav, k["target"]).mean() + 0.5 * mr_stft(k_out.isolated_wav, k["teacher_iso"]).mean()
                        res_l = mr_stft(k_out.residual_wav, k["teacher_res"]).mean()
                        kd_loss = 0.5 * (0.5 * gt_s + 0.5 * kd_s + 2.0 * stft_l + 0.25 * res_l)
                    kd_loss.backward()
                    total_loss_val += float(kd_loss.detach().item())

                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                lr = _cosine_lr(step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.step()
                step += 1
                running += total_loss_val
                n_b += 1
                if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                    break

            val_stats = _validate(student, val_loader, device, use_bf16)
            elapsed_min = (time.monotonic() - t0) / 60.0
            avg_loss = running / max(1, n_b)
            print(
                f"[student-kd] ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} "
                f"| val_SI-SDRi={val_stats['val_sisdri_db']:+.2f} dB "
                f"| pres_acc={val_stats['val_presence_acc']*100:.1f}% | {elapsed_min:.1f}m",
                flush=True,
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "step": step,
                    "train_loss": round(avg_loss, 4),
                    "val_sisdri_db": round(val_stats["val_sisdri_db"], 3),
                    "val_presence_acc": round(val_stats["val_presence_acc"], 4),
                    "elapsed_min": round(elapsed_min, 2),
                }
            )
            handle.flush()
            payload = {"model": _clean_state_dict(student), "config": s_cfg, "best_sisdri_db": best_sisdri, "arch": "student"}
            torch.save(payload, args.out_dir / "student_last.pt")
            if val_stats["val_sisdri_db"] > best_sisdri:
                best_sisdri = val_stats["val_sisdri_db"]
                payload["best_sisdri_db"] = best_sisdri
                torch.save(payload, args.out_dir / "student_best.pt")
            if elapsed_min >= args.max_minutes:
                print(f"[budget-guard] Reached max_minutes={args.max_minutes}; stopping cleanly.", flush=True)
                break

    print(f"STUDENT_KD_DONE best_val_sisdri={best_sisdri:+.2f} dB", flush=True)


if __name__ == "__main__":
    main()
