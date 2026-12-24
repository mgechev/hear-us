"""Train warm-started VoiceLock-TIGER Teacher and distill compact VoiceLock-TIGER Student."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from voicelock_ml.data.dataset import DynamicTSEDataset
from voicelock_ml.data.manifest import load_manifest
from voicelock_ml.data.mixer import DynamicMixtureGenerator, stage1_config, stage2_config
from voicelock_ml.losses.composite import LossWeights, VoiceLockTeacherLoss
from voicelock_ml.losses.distillation import VoiceLockDistillationLoss
from voicelock_ml.losses.sisdr import si_sdr
from voicelock_ml.models.voicelock_tiger import VoiceLockTIGER, VoiceLockTIGERConfig


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _build_loaders(args: argparse.Namespace, curriculum: str | None = None) -> tuple[DynamicTSEDataset, DataLoader, DataLoader]:
    aux = json.loads(args.aux_paths.read_text(encoding="utf-8")) if args.aux_paths else {}
    cur = curriculum or args.curriculum
    base_cfg = stage1_config() if cur == "clean" else stage2_config()
    cfg = base_cfg.__class__(**{**base_cfg.__dict__, "mix_sec": args.mix_sec, "enroll_sec": args.enroll_sec})
    train_gen = DynamicMixtureGenerator(
        load_manifest(args.train_manifest),
        noise_paths=aux.get("noises", {}).get("train", []),
        rir_paths=aux.get("rirs", {}).get("train", []),
        config=cfg,
    )
    val_gen = DynamicMixtureGenerator(
        load_manifest(args.val_manifest),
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
def _validate(model: VoiceLockTIGER, loader: DataLoader, device: torch.device, use_bf16: bool) -> dict[str, float]:
    model.eval()
    sisdris: list[float] = []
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
            sisdris.extend(imp.cpu().tolist())
        if out.presence_logits is not None:
            preds = (torch.sigmoid(out.presence_logits) > 0.5).float()
            pres_correct += float((preds == b["cand_labels"]).float().sum().item())
            pres_total += float(b["cand_labels"].numel())
    return {
        "val_sisdri_db": sum(sisdris) / max(1, len(sisdris)),
        "val_presence_acc": pres_correct / max(1.0, pres_total),
    }


def _clean_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Strip torch.compile '_orig_mod.' prefixes so checkpoints load cleanly in eager/export mode."""
    return {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/Distill warm-started VoiceLock-TIGER.")
    parser.add_argument("--mode", choices=["teacher", "distill"], required=True)
    parser.add_argument("--curriculum", choices=["clean", "noisy"], default="noisy")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--teacher-ckpt", type=Path, default=None)
    parser.add_argument("--num-blocks", type=int, default=6)
    parser.add_argument("--use-wavlm", action="store_true")
    parser.add_argument("--wavlm-lora-rank", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--train-samples-per-epoch", type=int, default=4800)
    parser.add_argument("--val-samples", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--mix-sec", type=float, default=3.0)
    parser.add_argument("--enroll-sec", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--backbone-lr-mult", type=float, default=0.3)
    parser.add_argument("--clean-warmup-epochs", type=int, default=0)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-minutes", type=float, default=600.0)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tiger_repo = "JusperLee/TIGER-speech-small" if args.mode == "distill" else "JusperLee/TIGER-speech"
    cfg = VoiceLockTIGERConfig(
        num_blocks=args.num_blocks,
        use_wavlm=(args.use_wavlm and args.mode == "teacher"),
        wavlm_lora_rank=args.wavlm_lora_rank if args.mode == "teacher" else 0,
        use_pretrained_campp=True,
        pretrained_tiger_repo=None if args.resume else tiger_repo,
        gradient_checkpointing=(device.type == "cuda" and args.num_blocks >= 6),
    )
    model = VoiceLockTIGER(cfg).to(device)
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        print(f"[resume] Loaded {args.resume}", flush=True)

    if args.compile and device.type == "cuda":
        model.blocks = nn.ModuleList([torch.compile(b) for b in model.blocks])
        print("[compile] Compiled TIGER blocks with torch.compile", flush=True)

    teacher = None
    if args.mode == "distill":
        if not args.teacher_ckpt:
            raise ValueError("--teacher-ckpt is required for --mode distill")
        t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
        t_cfg = t_ckpt["config"]
        teacher = VoiceLockTIGER(
            VoiceLockTIGERConfig(**{**t_cfg.__dict__, "pretrained_tiger_repo": None, "gradient_checkpointing": False})
        ).to(device)
        teacher.load_state_dict(t_ckpt["model"], strict=False)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[tiger-{args.mode}] trainable_params={n_train/1e6:.2f}M blocks={cfg.num_blocks} wavlm={cfg.use_wavlm}", flush=True)

    train_ds, train_loader, val_loader = _build_loaders(
        args, curriculum="clean" if args.clean_warmup_epochs > 0 else args.curriculum
    )
    teacher_crit = VoiceLockTeacherLoss(LossWeights(wavlm_perceptual=0.0))
    distill_crit = VoiceLockDistillationLoss()

    backbone_prefixes = ("BN.", "blocks.", "concat_blocks.")
    backbone_params = [
        p for n, p in model.named_parameters() if p.requires_grad and n.startswith(backbone_prefixes)
    ]
    head_params = [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(backbone_prefixes)
    ]
    trainable = backbone_params + head_params
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * args.backbone_lr_mult, "mult": args.backbone_lr_mult, "is_backbone": True},
            {"params": head_params, "lr": args.lr, "mult": 1.0, "is_backbone": False},
        ],
        lr=args.lr,
        weight_decay=1e-2,
    )
    total_steps = args.epochs * max(1, len(train_loader) // args.grad_accum)
    warmup_steps = max(80, int(0.04 * total_steps))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"tiger_{args.mode}_metrics.csv"
    t0 = time.monotonic()
    step = 0
    best_sisdri = -1e9

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "step", "train_loss", "val_sisdri_db", "val_presence_acc", "elapsed_min"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            if args.clean_warmup_epochs > 0 and epoch == args.clean_warmup_epochs + 1:
                print(f"[curriculum] Switching from clean warmup -> {args.curriculum} at epoch {epoch}", flush=True)
                train_ds, train_loader, val_loader = _build_loaders(args, curriculum=args.curriculum)
                best_sisdri = -1e9
            freeze_now = epoch <= args.freeze_backbone_epochs
            if epoch == 1 and freeze_now:
                print(f"[warmup] Holding pretrained TIGER backbone LR=0 for epochs 1..{args.freeze_backbone_epochs}", flush=True)
            elif args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs + 1:
                print(f"[warmup] Unfreezing pretrained TIGER backbone at epoch {epoch} (lr_mult={args.backbone_lr_mult})", flush=True)
            train_ds.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running = 0.0
            n_b = 0
            for b_idx, batch in enumerate(train_loader, start=1):
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        b["mixture"], b["pos_enrolls"], b["pos_mask"],
                        b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
                    )
                    if teacher is not None:
                        with torch.no_grad():
                            t_out = teacher(
                                b["mixture"], b["pos_enrolls"], b["pos_mask"],
                                b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
                            )
                        loss, _ = distill_crit(out, t_out, b)
                    else:
                        loss, _ = teacher_crit(out, b, speaker_encoder=model.speaker_encoder)
                    loss_scaled = loss / float(args.grad_accum)
                loss_scaled.backward()
                running += float(loss.detach().item())
                n_b += 1

                if b_idx % args.grad_accum == 0:
                    if freeze_now:
                        for p in backbone_params:
                            p.grad = None
                    torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                    lr = _cosine_lr(step, total_steps, warmup_steps, args.lr)
                    for pg in optimizer.param_groups:
                        if freeze_now and pg["is_backbone"]:
                            pg["lr"] = 0.0
                            pg["weight_decay"] = 0.0
                        else:
                            pg["lr"] = lr * pg["mult"]
                            pg["weight_decay"] = 1e-2
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1

                if args.log_every > 0 and b_idx % args.log_every == 0:
                    elapsed_min = (time.monotonic() - t0) / 60.0
                    print(
                        f"  [ep {epoch:02d} batch {b_idx}/{len(train_loader)}] "
                        f"loss={running / n_b:.3f} | {elapsed_min:.1f}m",
                        flush=True,
                    )

                if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                    break

            val_stats = _validate(model, val_loader, device, use_bf16)
            elapsed_min = (time.monotonic() - t0) / 60.0
            avg_loss = running / max(1, n_b)
            print(
                f"[tiger-{args.mode}] ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} "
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

            payload = {"model": _clean_state_dict(model), "config": cfg, "best_sisdri_db": best_sisdri, "arch": "tiger"}
            torch.save(payload, args.out_dir / f"tiger_{args.mode}_last.pt")
            if val_stats["val_sisdri_db"] > best_sisdri:
                best_sisdri = val_stats["val_sisdri_db"]
                payload["best_sisdri_db"] = best_sisdri
                torch.save(payload, args.out_dir / f"tiger_{args.mode}_best.pt")

            if elapsed_min >= args.max_minutes:
                print(f"[budget-guard] Reached max_minutes={args.max_minutes}; stopping cleanly.", flush=True)
                break

    print(f"TIGER_DONE mode={args.mode} best_val_sisdri={best_sisdri:+.2f} dB", flush=True)


if __name__ == "__main__":
    main()
