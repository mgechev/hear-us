"""3-stage curriculum training for VoiceLock-Teacher (bf16, grad checkpointing, budget guard)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from voicelock_ml.config import TeacherConfig
from voicelock_ml.data.dataset import DynamicTSEDataset
from voicelock_ml.data.manifest import load_manifest
from voicelock_ml.data.mixer import DynamicMixtureGenerator, stage1_config, stage2_config
from voicelock_ml.losses.composite import LossWeights, VoiceLockTeacherLoss
from voicelock_ml.losses.sisdr import si_sdr
from voicelock_ml.models.cfm_refiner import OneStepCFMRefiner
from voicelock_ml.models.teacher import VoiceLockTeacher


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _build_loaders(args: argparse.Namespace) -> tuple[DynamicTSEDataset, DataLoader, DataLoader]:
    aux = json.loads(args.aux_paths.read_text(encoding="utf-8")) if args.aux_paths else {}
    train_utts = load_manifest(args.train_manifest)
    val_utts = load_manifest(args.val_manifest)

    cfg = stage1_config() if args.stage == 1 else stage2_config()
    train_gen = DynamicMixtureGenerator(
        train_utts,
        noise_paths=aux.get("noises", {}).get("train", []),
        rir_paths=aux.get("rirs", {}).get("train", []),
        config=cfg,
    )
    val_gen = DynamicMixtureGenerator(
        val_utts,
        noise_paths=aux.get("noises", {}).get("val", []),
        rir_paths=aux.get("rirs", {}).get("val", []),
        config=cfg,
    )
    train_ds = DynamicTSEDataset(train_gen, epoch_size=args.train_samples_per_epoch, base_seed=args.seed)
    val_ds = DynamicTSEDataset(val_gen, epoch_size=args.val_samples, base_seed=args.seed + 999, deterministic=True)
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
def _validate(model: VoiceLockTeacher, loader: DataLoader, device: torch.device, use_bf16: bool) -> dict[str, float]:
    model.eval()
    sisdri_vals: list[float] = []
    pres_correct = 0.0
    pres_total = 0.0
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(
                b["mixture"], b["pos_enrolls"], b["pos_mask"],
                b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
            )
        present = b["target_present"] > 0.5
        if present.any():
            imp = si_sdr(out.isolated_wav[present], b["target"][present]) - si_sdr(
                b["mixture"][present], b["target"][present]
            )
            sisdri_vals.extend(imp.cpu().tolist())
        if out.presence_logits is not None:
            preds = (torch.sigmoid(out.presence_logits) > 0.5).float()
            pres_correct += float((preds == b["cand_labels"]).float().sum().item())
            pres_total += float(b["cand_labels"].numel())

    return {
        "val_sisdri_db": sum(sisdri_vals) / max(1, len(sisdri_vals)),
        "val_presence_acc": pres_correct / max(1.0, pres_total),
    }


def _save_checkpoint(
    path: Path,
    model: VoiceLockTeacher,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    best_sisdri: float,
    cfg: TeacherConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_sisdri_db": best_sisdri,
            "config": cfg,
        },
        path,
    )


def _train_cfm_refiner(
    teacher: VoiceLockTeacher,
    train_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    steps: int,
    use_bf16: bool,
) -> None:
    """Optional Stage 3 ablation: lightweight 1-step CFM spectral refiner."""
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    refiner = OneStepCFMRefiner().to(device)
    opt = torch.optim.AdamW(refiner.parameters(), lr=3e-4, weight_decay=1e-4)
    for step, batch in enumerate(train_loader, start=1):
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            anchor = teacher(
                b["mixture"], b["pos_enrolls"], b["pos_mask"], b["neg_enrolls"], b["neg_mask"]
            ).isolated_spec
            mix_spec = teacher.stft.stft(b["mixture"])
            tgt_spec = teacher.stft.stft(b["target"])
        opt.zero_grad(set_to_none=True)
        loss = refiner.training_loss(tgt_spec, anchor.detach(), mix_spec)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
        opt.step()
        if step % 50 == 0 or step == steps:
            print(f"[cfm] step {step}/{steps} loss={loss.item():.4f}")
        if step >= steps:
            break
    torch.save({"refiner": refiner.state_dict()}, out_dir / "cfm_refiner.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VoiceLock-Teacher (Stages 1, 2, or 3).")
    parser.add_argument("--stage", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-samples-per-epoch", type=int, default=8000)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--no-wavlm", action="store_true")
    parser.add_argument("--use-pretrained-campp", action="store_true")
    parser.add_argument("--wavlm-lora-rank", type=int, default=0)
    parser.add_argument("--train-cfm-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    cfg = TeacherConfig(
        use_wavlm=not args.no_wavlm,
        use_pretrained_campp=args.use_pretrained_campp,
        wavlm_freeze=True,
        wavlm_lora_rank=args.wavlm_lora_rank if args.stage >= 2 else 0,
        gradient_checkpointing=(device.type == "cuda"),
    )
    model = VoiceLockTeacher(cfg).to(device)
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        print(f"[resume] Loaded weights from {args.resume}")

    train_ds, train_loader, val_loader = _build_loaders(args)
    if args.stage == 3 and args.train_cfm_steps > 0:
        _train_cfm_refiner(model, train_loader, device, args.out_dir, args.train_cfm_steps, use_bf16)
        return

    criterion = VoiceLockTeacherLoss(
        LossWeights(wavlm_perceptual=0.0 if args.no_wavlm else 0.35)
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * max(1, len(train_loader) // args.grad_accum)
    warmup_steps = max(100, int(0.05 * total_steps))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / f"stage{args.stage}_metrics.csv"
    t_start = time.monotonic()
    global_step = 0
    best_sisdri = -1e9

    with log_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=["epoch", "step", "train_loss", "val_sisdri_db", "val_presence_acc", "elapsed_min"]
        )
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0

            for b_idx, batch in enumerate(train_loader, start=1):
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        b["mixture"], b["pos_enrolls"], b["pos_mask"],
                        b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
                    )
                    loss, _ = criterion(out, b, speaker_encoder=model.speaker_encoder)
                    loss_scaled = loss / float(args.grad_accum)
                loss_scaled.backward()
                running_loss += float(loss.detach().item())
                n_batches += 1

                if b_idx % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                    lr = _cosine_lr(global_step, total_steps, warmup_steps, args.lr)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                elapsed_min = (time.monotonic() - t_start) / 60.0
                if elapsed_min >= args.max_minutes:
                    break

            val_stats = _validate(model, val_loader, device, use_bf16)
            elapsed_min = (time.monotonic() - t_start) / 60.0
            avg_loss = running_loss / max(1, n_batches)
            print(
                f"[stage {args.stage}] ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} "
                f"| val_SI-SDRi={val_stats['val_sisdri_db']:+.2f} dB "
                f"| pres_acc={val_stats['val_presence_acc']*100:.1f}% | {elapsed_min:.1f}m"
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "train_loss": round(avg_loss, 4),
                    "val_sisdri_db": round(val_stats["val_sisdri_db"], 3),
                    "val_presence_acc": round(val_stats["val_presence_acc"], 4),
                    "elapsed_min": round(elapsed_min, 2),
                }
            )
            csv_file.flush()

            _save_checkpoint(args.out_dir / f"stage{args.stage}_last.pt", model, optimizer, epoch, global_step, best_sisdri, cfg)
            if val_stats["val_sisdri_db"] > best_sisdri:
                best_sisdri = val_stats["val_sisdri_db"]
                _save_checkpoint(args.out_dir / f"stage{args.stage}_best.pt", model, optimizer, epoch, global_step, best_sisdri, cfg)

            if elapsed_min >= args.max_minutes:
                print(f"[budget-guard] Reached max_minutes={args.max_minutes}; stopping cleanly.")
                break

    print(f"TRAIN_DONE stage={args.stage} best_val_sisdri={best_sisdri:+.2f} dB")


if __name__ == "__main__":
    main()
