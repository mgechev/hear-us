"""Evaluate VoiceLock Teacher or Student across held-out SOTA benchmarks + Whisper WER + Spk ID."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from voicelock_ml.config import SAMPLE_RATE, StudentConfig, TeacherConfig
from voicelock_ml.data.dataset import BenchmarkManifestDataset
from voicelock_ml.data.mixer import load_audio_mono
from voicelock_ml.eval.metrics import (
    compute_estoi,
    compute_pesq,
    compute_sisdr_improvement,
    compute_target_absent_suppression_db,
    compute_timing_f1,
    compute_word_error_rate,
)
from voicelock_ml.models.student import VoiceLockStudent
from voicelock_ml.models.teacher import VoiceLockTeacher
from voicelock_ml.models.voicelock_tiger import VoiceLockTIGER, VoiceLockTIGERConfig
from voicelock_ml.streaming.ola import ChunkedOverlapAddEngine


def _load_model(arch: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if arch == "tiger" or ckpt.get("arch") == "tiger":
        raw_cfg = ckpt.get("config") or VoiceLockTIGERConfig(pretrained_tiger_repo=None)
        cfg = VoiceLockTIGERConfig(**{**raw_cfg.__dict__, "pretrained_tiger_repo": None, "gradient_checkpointing": False})
        model = VoiceLockTIGER(cfg)
    elif arch == "teacher":
        model = VoiceLockTeacher(ckpt.get("config") or TeacherConfig())
    else:
        model = VoiceLockStudent(ckpt.get("config") or StudentConfig())
    model.load_state_dict(ckpt["model"], strict=False)
    return model.to(device).eval()


def _load_whisper(model_size: str, device: torch.device):
    from faster_whisper import WhisperModel

    dev = "cuda" if device.type == "cuda" else "cpu"
    ctype = "float16" if dev == "cuda" else "int8"
    return WhisperModel(model_size, device=dev, compute_type=ctype)


def _transcribe(whisper_model, wav: np.ndarray, language: str) -> str:
    segments, _ = whisper_model.transcribe(wav.astype(np.float32), language=language, beam_size=3)
    return " ".join(seg.text.strip() for seg in segments).strip()


@torch.no_grad()
def _embed_for_id(model, wav: torch.Tensor) -> torch.Tensor:
    embed_fn = getattr(model.speaker_encoder, "embed_frozen", None)
    if callable(embed_fn):
        return embed_fn(wav)
    emb, _ = model.speaker_encoder(wav)
    return emb


@torch.no_grad()
def _build_gallery_embeddings(model, gallery: dict[str, str], device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for spk, path in gallery.items():
        wav = torch.from_numpy(load_audio_mono(path, SAMPLE_RATE)[: 4 * SAMPLE_RATE]).unsqueeze(0).to(device)
        out[spk] = _embed_for_id(model, wav).squeeze(0)
    return out


@torch.no_grad()
def _infer_clip(model, item: dict, device: torch.device, use_neg: bool, streaming: bool) -> np.ndarray:
    mix = item["mixture"].numpy()
    pos_e = item["pos_enrolls"].unsqueeze(0).to(device)
    pos_m = item["pos_mask"].unsqueeze(0).to(device)
    neg_e = item["neg_enrolls"].unsqueeze(0).to(device)
    neg_m = (item["neg_mask"] if use_neg else torch.zeros_like(item["neg_mask"])).unsqueeze(0).to(device)

    if not streaming:
        out = model(item["mixture"].unsqueeze(0).to(device), pos_e, pos_m, neg_e, neg_m)
        return out.isolated_wav.squeeze(0).cpu().numpy()

    ola = ChunkedOverlapAddEngine()

    def _proc(window: np.ndarray) -> np.ndarray:
        w = torch.from_numpy(window).unsqueeze(0).to(device)
        return model(w, pos_e, pos_m, neg_e, neg_m).isolated_wav.squeeze(0).cpu().numpy()

    return ola.process_stream(mix, _proc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VoiceLock model on held-out benchmarks.")
    parser.add_argument("--arch", choices=["teacher", "student", "tiger"], required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--disable-neg-prompt", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--whisper-model", default=None, help="e.g. small or large-v3-turbo")
    parser.add_argument("--save-demo-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = _load_model(args.arch, args.ckpt, device)
    ds = BenchmarkManifestDataset(args.manifest)
    raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    gallery = raw_manifest.get("speaker_gallery", {}) if isinstance(raw_manifest, dict) else {}
    gallery_embs = _build_gallery_embeddings(model, gallery, device) if gallery else {}
    whisper = _load_whisper(args.whisper_model, device) if args.whisper_model else None

    sisdris, pesqs, estois, f1s, wers, spk_sims, absent_dbs = [], [], [], [], [], [], []
    id_correct, id_total = 0, 0
    n_items = min(len(ds), args.limit) if args.limit else len(ds)

    if args.save_demo_dir:
        args.save_demo_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(n_items):
        item = ds[idx]
        mix = item["mixture"].numpy()
        tgt = item["target"].numpy()
        est = _infer_clip(model, item, device, not args.disable_neg_prompt, args.streaming)

        if args.save_demo_dir and idx < 3:
            sf.write(str(args.save_demo_dir / f"{item['id']}_before.wav"), mix, SAMPLE_RATE)
            sf.write(str(args.save_demo_dir / f"{item['id']}_after.wav"), est, SAMPLE_RATE)

        if float(item["target_present"].item()) > 0.5:
            sisdris.append(compute_sisdr_improvement(est, tgt, mix))
            p = compute_pesq(est, tgt, SAMPLE_RATE)
            e = compute_estoi(est, tgt, SAMPLE_RATE)
            if p is not None:
                pesqs.append(p)
            if e is not None:
                estois.append(e)
            f1s.append(compute_timing_f1(est, tgt))

            with torch.no_grad():
                est_e = _embed_for_id(model, torch.from_numpy(est).unsqueeze(0).to(device))
                tgt_e = _embed_for_id(model, torch.from_numpy(tgt).unsqueeze(0).to(device))
                spk_sims.append(float(F.cosine_similarity(est_e, tgt_e).item()))
                if gallery_embs and item["target_speaker_id"] in gallery_embs:
                    best_spk = max(
                        gallery_embs.items(),
                        key=lambda kv: float(F.cosine_similarity(est_e, kv[1].unsqueeze(0)).item()),
                    )[0]
                    id_correct += int(best_spk == item["target_speaker_id"])
                    id_total += 1

            if whisper is not None and item["transcript"]:
                hyp = _transcribe(whisper, est, item["language"])
                wers.append(compute_word_error_rate(item["transcript"], hyp))
        else:
            absent_dbs.append(compute_target_absent_suppression_db(est, mix))

    summary = {
        "arch": args.arch,
        "streaming": args.streaming,
        "use_neg_prompt": not args.disable_neg_prompt,
        "manifest": str(args.manifest),
        "num_samples": n_items,
        "sisdri_db": round(float(np.mean(sisdris)), 3) if sisdris else 0.0,
        "pesq_wb": round(float(np.mean(pesqs)), 3) if pesqs else None,
        "estoi": round(float(np.mean(estois)), 4) if estois else None,
        "timing_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else None,
        "whisper_wer_pct": round(float(np.mean(wers)) * 100.0, 2) if wers else None,
        "top1_spk_id_pct": round(100.0 * id_correct / id_total, 2) if id_total else None,
        "absent_suppression_db": round(float(np.mean(absent_dbs)), 2) if absent_dbs else None,
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
