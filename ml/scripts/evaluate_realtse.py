"""Evaluate VoiceLock Teacher or Student on REAL-TSE/REAL-T conversational DEV benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from voicelock_ml.config import SAMPLE_RATE, StudentConfig, TeacherConfig
from voicelock_ml.data.augment import fit_or_crop, normalize_peak
from voicelock_ml.data.mixer import load_audio_mono
from voicelock_ml.eval.metrics import compute_word_error_rate
from voicelock_ml.models.student import VoiceLockStudent
from voicelock_ml.models.teacher import VoiceLockTeacher
from voicelock_ml.models.voicelock_tiger import VoiceLockTIGER, VoiceLockTIGERConfig
from voicelock_ml.streaming.ola import ChunkedOverlapAddEngine


def _find_wav(root: Path, stem: str) -> Path | None:
    matches = list(root.rglob(f"{stem}.wav"))
    return matches[0] if matches else None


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VoiceLock on REAL-TSE DEV split.")
    parser.add_argument("--arch", choices=["teacher", "student", "tiger"], required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--realtse-root", type=Path, required=True)
    parser.add_argument("--corpora", nargs="+", default=["AMI", "CHiME6", "DipCo"])
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--limit-per-corpus", type=int, default=40)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from faster_whisper import WhisperModel

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = _load_model(args.arch, args.ckpt, device)
    dev_dir = args.realtse_root / "REAL-T-dev"
    w_dev = "cuda" if device.type == "cuda" else "cpu"
    whisper = WhisperModel(args.whisper_model, device=w_dev, compute_type="float16" if w_dev == "cuda" else "int8")

    # Index wavs once for O(1) lookup
    wav_index = {p.stem: p for p in dev_dir.rglob("*.wav")}
    ola = ChunkedOverlapAddEngine()

    ter_scores, spk_sims = [], []
    seen_pairs: set[tuple[str, str]] = set()
    rng = np.random.default_rng(0)

    for corpus in args.corpora:
        meta_csv = dev_dir / "DEV" / f"{corpus}_meta.csv"
        if not meta_csv.exists():
            continue
        count = 0
        with meta_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mix_stem = row["mixture_utterance"].strip()
                enr_stem = row["enrolment_speakers_utterance"].strip()
                spk = row["speaker"].strip()
                if (mix_stem, spk) in seen_pairs:
                    continue
                mix_p = wav_index.get(mix_stem)
                enr_p = wav_index.get(enr_stem)
                if not mix_p or not enr_p:
                    continue
                seen_pairs.add((mix_stem, spk))

                mix_wav = load_audio_mono(str(mix_p), SAMPLE_RATE)
                enr_wav = normalize_peak(
                    fit_or_crop(load_audio_mono(str(enr_p), SAMPLE_RATE), 4 * SAMPLE_RATE, rng), 0.9
                )
                pos_e = torch.from_numpy(enr_wav).view(1, 1, -1).to(device)
                pos_m = torch.ones((1, 1), device=device)
                neg_e = torch.zeros_like(pos_e)
                neg_m = torch.zeros((1, 1), device=device)

                with torch.no_grad():
                    est = ola.process_stream(
                        mix_wav,
                        lambda w: model(
                            torch.from_numpy(w).unsqueeze(0).to(device), pos_e, pos_m, neg_e, neg_m
                        ).isolated_wav.squeeze(0).cpu().numpy(),
                    )
                    embed_fn = getattr(model.speaker_encoder, "embed_frozen", None)
                    if callable(embed_fn):
                        est_e = embed_fn(torch.from_numpy(est[: 8 * SAMPLE_RATE]).unsqueeze(0).to(device))
                        ref_e = embed_fn(torch.from_numpy(enr_wav).unsqueeze(0).to(device))
                    else:
                        est_e, _ = model.speaker_encoder(torch.from_numpy(est[: 8 * SAMPLE_RATE]).unsqueeze(0).to(device))
                        ref_e, _ = model.speaker_encoder(torch.from_numpy(enr_wav).unsqueeze(0).to(device))
                    spk_sims.append(float(F.cosine_similarity(est_e, ref_e).item()))

                lang = row.get("language", "en").strip() or "en"
                segs, _ = whisper.transcribe(est.astype(np.float32), language=lang, beam_size=3)
                hyp = " ".join(s.text.strip() for s in segs).strip()
                ter_scores.append(compute_word_error_rate(row.get("ground_truth_transcript", ""), hyp))
                count += 1
                if count >= args.limit_per_corpus:
                    break

    result = {
        "benchmark": "REAL-T-dev",
        "arch": args.arch,
        "num_samples": len(ter_scores),
        "whisper_ter_pct": round(float(np.mean(ter_scores)) * 100.0, 2) if ter_scores else None,
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else None,
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
