"""Distill frozen VoiceLock-Teacher into compact on-device VoiceLock-Student (M4)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill VoiceLock-Teacher -> VoiceLock-Student.")
    parser.add_argument("--teacher-ckpt", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-samples-per-epoch", type=int, default=8000)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-minutes", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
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
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[distill] Student params={n_params/1e6:.2f}M (FP16 ~{n_params*2/1e6:.1f} MB)")

    aux = json.loads(args.aux_paths.read_text(encoding="utf-8")) if args.aux_paths else {}
    train_gen = DynamicMixtureGenerator(
        load_manifest(args.train_manifest),
        noise_paths=aux.get("noises", {}).get("train", []),
        rir_paths=aux.get("rirs", {}).get("train", []),
        config=stage2_config(),
    )
    val_gen = DynamicMixtureGenerator(
        load_manifest(args.val_manifest),
        noise_paths=aux.get("noises", {}).get("val", []),
        rir_paths=aux.get("rirs", {}).get("val", []),
        config=stage2_config(),
    )
    train_ds = DynamicTSEDataset(train_gen, epoch_size=args.train_samples_per_epoch, base_seed=args.seed)
    val_ds = DynamicTSEDataset(val_gen, epoch_size=args.val_samples, base_seed=args.seed + 777, deterministic=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=max(1, args.num_workers // 2), pin_memory=True)

    criterion = VoiceLockDistillationLoss()
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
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
            for batch in train_loader:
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
                torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
                lr = _cosine_lr(step, total_steps, warmup, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.step()
                step += 1
                running += float(loss.detach().item())
                n_b += 1
                if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                    break

            val_stats = _validate(student, val_loader, device, use_bf16)
            elapsed_min = (time.monotonic() - t0) / 60.0
            avg_loss = running / max(1, n_b)
            print(
                f"[distill] ep {epoch:02d}/{args.epochs} | loss={avg_loss:.3f} "
                f"| val_SI-SDRi={val_stats['val_sisdri_db']:+.2f} dB "
                f"| pres_acc={val_stats['val_presence_acc']*100:.1f}% | {elapsed_min:.1f}m"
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
            payload = {"model": student.state_dict(), "config": s_cfg, "best_sisdri_db": best_sisdri}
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
