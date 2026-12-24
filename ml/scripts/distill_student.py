"""Distill frozen VoiceLock-Teacher into compact on-device VoiceLock-Student (M4)."""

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

from voicelock_ml.config import StudentConfig, TeacherConfig
from voicelock_ml.data.dataset import DynamicTSEDataset
from voicelock_ml.data.manifest import load_manifest
from voicelock_ml.data.mixer import DynamicMixtureGenerator, stage2_config
from voicelock_ml.losses.distillation import VoiceLockDistillationLoss
from voicelock_ml.losses.sisdr import si_sdr
from voicelock_ml.models.student import VoiceLockStudent
from voicelock_ml.models.teacher import VoiceLockTeacher
from voicelock_ml.models.voicelock_tiger import VoiceLockTIGER, VoiceLockTIGERConfig


def _cosine_lr(step: int, total_steps: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def _validate(student: VoiceLockStudent, loader: DataLoader, device: torch.device, use_bf16: bool) -> dict[str, float]:
    student.eval()
    sisdris: list[float] = []
    correct = 0.0
    total = 0.0
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = student(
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
            correct += float((preds == b["cand_labels"]).float().sum().item())
            total += float(b["cand_labels"].numel())
    return {
        "val_sisdri_db": sum(sisdris) / max(1, len(sisdris)),
        "val_presence_acc": correct / max(1.0, total),
    }


def _clean_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Strip torch.compile '_orig_mod.' prefixes so checkpoints load cleanly in eager/export mode."""
    return {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill VoiceLock-Teacher -> VoiceLock-Student.")
    parser.add_argument("--teacher-ckpt", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--train-samples-per-epoch", type=int, default=6400)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--mix-sec", type=float, default=3.0)
    parser.add_argument("--enroll-sec", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--max-minutes", type=float, default=360.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    if ckpt.get("arch") == "tiger":
        raw_cfg = ckpt.get("config") or VoiceLockTIGERConfig(pretrained_tiger_repo=None)
        t_cfg = VoiceLockTIGERConfig(
            **{**raw_cfg.__dict__, "pretrained_tiger_repo": None, "gradient_checkpointing": False}
        )
        teacher = VoiceLockTIGER(t_cfg).to(device)
        t_emb_dim = t_cfg.teacher_emb_dim
    else:
        t_cfg = ckpt.get("config") or TeacherConfig()
        teacher = VoiceLockTeacher(t_cfg).to(device)
        t_emb_dim = t_cfg.emb_dim
    teacher.load_state_dict(ckpt["model"], strict=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    s_cfg = StudentConfig(
        teacher_emb_dim=t_emb_dim,
        use_pretrained_campp=getattr(t_cfg, "use_pretrained_campp", False),
    )
    student = VoiceLockStudent(s_cfg).to(device)
    if args.compile and device.type == "cuda":
        teacher.blocks = nn.ModuleList([torch.compile(b) for b in teacher.blocks])
        student.blocks = nn.ModuleList([torch.compile(b) for b in student.blocks])
        print("[compile] Compiled Teacher & Student blocks with torch.compile", flush=True)
    n_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"[distill] Student trainable_params={n_params/1e6:.2f}M (FP16 ~{n_params*2/1e6:.1f} MB)", flush=True)

    aux = json.loads(args.aux_paths.read_text(encoding="utf-8")) if args.aux_paths else {}
    base_cfg = stage2_config()
    mcfg = base_cfg.__class__(**{**base_cfg.__dict__, "mix_sec": args.mix_sec, "enroll_sec": args.enroll_sec})
    train_gen = DynamicMixtureGenerator(
        load_manifest(args.train_manifest),
        noise_paths=aux.get("noises", {}).get("train", []),
        rir_paths=aux.get("rirs", {}).get("train", []),
        config=mcfg,
    )
    val_gen = DynamicMixtureGenerator(
        load_manifest(args.val_manifest),
        noise_paths=aux.get("noises", {}).get("val", []),
        rir_paths=aux.get("rirs", {}).get("val", []),
        config=mcfg,
    )
    train_ds = DynamicTSEDataset(train_gen, epoch_size=args.train_samples_per_epoch, base_seed=args.seed)
    val_ds = DynamicTSEDataset(val_gen, epoch_size=args.val_samples, base_seed=args.seed + 777, deterministic=True)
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

    criterion = VoiceLockDistillationLoss()
    trainable = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    total_steps = args.epochs * len(train_loader)
    warmup = max(100, int(0.05 * total_steps))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    step = 0
    best_sisdri = -1e9

    with (args.out_dir / "distill_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "step", "loss", "val_sisdri_db", "val_presence_acc", "elapsed_min"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_ds.set_epoch(epoch)
            student.train()
            running = 0.0
            n_b = 0
            for b_idx, batch in enumerate(train_loader, start=1):
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    t_out = teacher(
                        b["mixture"], b["pos_enrolls"], b["pos_mask"],
                        b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
                    )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    s_out = student(
                        b["mixture"], b["pos_enrolls"], b["pos_mask"],
                        b["neg_enrolls"], b["neg_mask"], b["cand_enrolls"],
                    )
                    loss, _ = criterion(s_out, t_out, b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                lr = _cosine_lr(step, total_steps, warmup, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.step()
                step += 1
                running += float(loss.detach().item())
                n_b += 1
                if args.log_every > 0 and b_idx % args.log_every == 0:
                    print(
                        f"  [distill ep {epoch:02d} batch {b_idx}/{len(train_loader)}] "
                        f"loss={running / n_b:.3f} | {(time.monotonic() - t0)/60.0:.1f}m",
                        flush=True,
                    )
                if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                    break

            val_stats = _validate(student, val_loader, device, use_bf16)
            elapsed_min = (time.monotonic() - t0) / 60.0
            avg_loss = running / max(1, n_b)
            print(
                f"[distill] ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} "
                f"| val_SI-SDRi={val_stats['val_sisdri_db']:+.2f} dB "
                f"| pres_acc={val_stats['val_presence_acc']*100:.1f}% | {elapsed_min:.1f}m",
                flush=True,
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "step": step,
                    "loss": round(avg_loss, 4),
                    "val_sisdri_db": round(val_stats["val_sisdri_db"], 3),
                    "val_presence_acc": round(val_stats["val_presence_acc"], 4),
                    "elapsed_min": round(elapsed_min, 2),
                }
            )
            f.flush()
            payload = {"model": _clean_state_dict(student), "config": s_cfg, "best_sisdri_db": best_sisdri, "arch": "student"}
            torch.save(payload, args.out_dir / "student_last.pt")
            if val_stats["val_sisdri_db"] > best_sisdri:
                best_sisdri = val_stats["val_sisdri_db"]
                payload["best_sisdri_db"] = best_sisdri
                torch.save(payload, args.out_dir / "student_best.pt")
            if elapsed_min >= args.max_minutes:
                break

    print(f"DISTILL_DONE best_val_sisdri={best_sisdri:+.2f} dB")


if __name__ == "__main__":
    main()
