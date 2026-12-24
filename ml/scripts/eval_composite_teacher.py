"""Evaluate Apache-2.0 VoiceLockCompositeTeacher across all 5 held-out benchmarks + REAL-TSE."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.augment import fit_or_crop, normalize_peak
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
from voicelock_ml.models.composite_teacher import VoiceLockCompositeTeacher


def _load_whisper(model_size: str, device: torch.device):
    from faster_whisper import WhisperModel

    dev = "cuda" if device.type == "cuda" else "cpu"
    return WhisperModel(model_size, device=dev, compute_type="float16" if dev == "cuda" else "int8")


def _transcribe(whisper, wav: np.ndarray, language: str) -> str:
    segs, _ = whisper.transcribe(wav.astype(np.float32), language=language, beam_size=3)
    return " ".join(s.text.strip() for s in segs).strip()


def _eval_manifest(
    teacher: VoiceLockCompositeTeacher,
    manifest_path: Path,
    use_neg: bool,
    whisper=None,
    save_demo_dir: Path | None = None,
    limit: int | None = None,
) -> dict:
    ds = BenchmarkManifestDataset(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    gallery = raw.get("speaker_gallery", {}) if isinstance(raw, dict) else {}
    gal_embs = {
        sid: teacher.embed(load_audio_mono(p, SAMPLE_RATE)[: 4 * SAMPLE_RATE]).squeeze(0)
        for sid, p in gallery.items()
    }
    if save_demo_dir:
        save_demo_dir.mkdir(parents=True, exist_ok=True)

    sisdris, pesqs, estois, f1s, wers, spk_sims, absent_dbs = [], [], [], [], [], [], []
    id_ok, id_tot = 0, 0
    n_items = min(len(ds), limit) if limit else len(ds)

    for idx in range(n_items):
        it = ds[idx]
        mix = it["mixture"].numpy()
        tgt = it["target"].numpy()
        res = teacher.extract(
            mix,
            it["pos_enrolls"].numpy(),
            it["pos_mask"].numpy(),
            it["neg_enrolls"].numpy() if use_neg else None,
            it["neg_mask"].numpy() if use_neg else None,
        )
        est = res.isolated_wav
        if save_demo_dir and idx < 3 and float(it["target_present"].item()) > 0.5:
            sf.write(str(save_demo_dir / f"{it['id']}_before.wav"), mix, SAMPLE_RATE)
            sf.write(str(save_demo_dir / f"{it['id']}_after.wav"), est, SAMPLE_RATE)

        if float(it["target_present"].item()) > 0.5:
            sisdris.append(compute_sisdr_improvement(est, tgt, mix))
            p = compute_pesq(est, tgt, SAMPLE_RATE)
            e = compute_estoi(est, tgt, SAMPLE_RATE)
            if p is not None:
                pesqs.append(p)
            if e is not None:
                estois.append(e)
            f1s.append(compute_timing_f1(est, tgt))
            est_e = teacher.embed(est)
            tgt_e = teacher.embed(tgt)
            spk_sims.append(float(F.cosine_similarity(est_e, tgt_e).item()))
            if gal_embs and it["target_speaker_id"] in gal_embs:
                best_sid = max(
                    gal_embs.items(),
                    key=lambda kv: float(F.cosine_similarity(est_e, kv[1].unsqueeze(0)).item()),
                )[0]
                id_ok += int(best_sid == it["target_speaker_id"])
                id_tot += 1
            if whisper is not None and it["transcript"]:
                wers.append(compute_word_error_rate(it["transcript"], _transcribe(whisper, est, it["language"])))
        else:
            absent_dbs.append(compute_target_absent_suppression_db(est, mix))

    return {
        "manifest": manifest_path.name,
        "use_neg_prompt": use_neg,
        "num_samples": n_items,
        "sisdri_db": round(float(np.mean(sisdris)), 3) if sisdris else 0.0,
        "sisdri_median_db": round(float(np.median(sisdris)), 3) if sisdris else 0.0,
        "pesq_wb": round(float(np.mean(pesqs)), 3) if pesqs else None,
        "estoi": round(float(np.mean(estois)), 4) if estois else None,
        "timing_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else None,
        "whisper_wer_pct": round(float(np.mean(wers)) * 100.0, 2) if wers else None,
        "top1_spk_id_pct": round(100.0 * id_ok / id_tot, 2) if id_tot else None,
        "absent_suppression_db": round(float(np.mean(absent_dbs)), 2) if absent_dbs else None,
    }


def _eval_realtse(
    teacher: VoiceLockCompositeTeacher,
    realtse_root: Path,
    whisper,
    limit_per_corpus: int = 30,
) -> dict:
    dev_dir = realtse_root / "REAL-T-dev"
    wav_index = {p.stem: p for p in dev_dir.rglob("*.wav")}
    rng = np.random.default_rng(0)
    ters, spk_sims = [], []
    seen: set[tuple[str, str]] = set()
    for corpus in ["AMI", "CHiME6", "DipCo"]:
        meta_csv = dev_dir / "DEV" / f"{corpus}_meta.csv"
        if not meta_csv.exists():
            continue
        count = 0
        with meta_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mix_stem = row["mixture_utterance"].strip()
                enr_stem = row["enrolment_speakers_utterance"].strip()
                spk = row["speaker"].strip()
                if (mix_stem, spk) in seen or mix_stem not in wav_index or enr_stem not in wav_index:
                    continue
                seen.add((mix_stem, spk))
                mix_wav = load_audio_mono(str(wav_index[mix_stem]), SAMPLE_RATE)
                enr_wav = normalize_peak(
                    fit_or_crop(load_audio_mono(str(wav_index[enr_stem]), SAMPLE_RATE), 4 * SAMPLE_RATE, rng), 0.9
                )
                res = teacher.extract(mix_wav, enr_wav[None, :], np.ones(1, dtype=np.float32))
                est = res.isolated_wav
                est_e = teacher.embed(est[: 8 * SAMPLE_RATE])
                ref_e = teacher.embed(enr_wav)
                spk_sims.append(float(F.cosine_similarity(est_e, ref_e).item()))
                lang = row.get("language", "en").strip() or "en"
                ters.append(compute_word_error_rate(row.get("ground_truth_transcript", ""), _transcribe(whisper, est, lang)))
                count += 1
                if count >= limit_per_corpus:
                    break
    return {
        "benchmark": "REAL-T-dev",
        "num_samples": len(ters),
        "whisper_ter_pct": round(float(np.mean(ters)) * 100.0, 2) if ters else None,
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VoiceLockCompositeTeacher across all 5 benchmarks.")
    parser.add_argument("--bench-dir", type=Path, default=Path("/workspace/data/benchmarks"))
    parser.add_argument("--realtse-root", type=Path, default=Path("/workspace/data/real_tse"))
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/runs/eval_composite_teacher"))
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = VoiceLockCompositeTeacher(device=device)
    whisper = _load_whisper(args.whisper_model, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "libri2mix_noisy": _eval_manifest(
            teacher, args.bench_dir / "libri2mix_noisy_test.json", True, None, args.out_dir / "samples/libri2mix", args.limit
        ),
        "whamr": _eval_manifest(
            teacher, args.bench_dir / "whamr_test.json", True, None, args.out_dir / "samples/whamr", args.limit
        ),
        "noisy_pos_only": _eval_manifest(
            teacher, args.bench_dir / "noisy_pos_neg_test.json", False, None, None, args.limit
        ),
        "noisy_pos_neg": _eval_manifest(
            teacher, args.bench_dir / "noisy_pos_neg_test.json", True, None, None, args.limit
        ),
        "bg_cocktail": _eval_manifest(
            teacher, args.bench_dir / "bg_cocktail_test.json", True, whisper, args.out_dir / "samples/bg_cocktail", args.limit
        ),
        "realtse_dev": _eval_realtse(teacher, args.realtse_root, whisper, limit_per_corpus=30),
    }
    print(json.dumps(results, indent=2), flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
