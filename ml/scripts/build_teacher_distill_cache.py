"""Pre-generate speaker-disjoint SOTA Teacher soft-target cache strictly from training splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.manifest import load_manifest
from voicelock_ml.data.mixer import DynamicMixtureGenerator, stage2_config
from voicelock_ml.models.composite_teacher import VoiceLockCompositeTeacher


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Composite SOTA Teacher soft-target cache.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--mix-sec", type=float, default=3.0)
    parser.add_argument("--enroll-sec", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    aux = json.loads(args.aux_paths.read_text(encoding="utf-8"))
    base = stage2_config()
    cfg = base.__class__(
        **{
            **base.__dict__,
            "mix_sec": args.mix_sec,
            "enroll_sec": args.enroll_sec,
            "target_k_probs": (0.0, 0.85, 0.15, 0.0),
        }
    )
    gen = DynamicMixtureGenerator(
        load_manifest(args.train_manifest),
        noise_paths=aux.get("noises", {}).get("train", []),
        rir_paths=aux.get("rirs", {}).get("train", []),
        config=cfg,
    )
    teacher = VoiceLockCompositeTeacher(device="cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    records: list[dict] = []
    t0 = time.monotonic()

    for idx in range(args.num_samples):
        item = gen.sample(rng)
        res = teacher.extract(
            item["mixture"],
            item["pos_enrolls"],
            item["pos_mask"],
            item["neg_enrolls"],
            item["neg_mask"],
        )
        # Keep only high-confidence Teacher separations where Teacher agrees with target presence
        if not res.target_present:
            continue
        stem = f"kd_{idx:05d}"
        mix_p = audio_dir / f"{stem}_mix.wav"
        tgt_p = audio_dir / f"{stem}_tgt.wav"
        t_iso_p = audio_dir / f"{stem}_tiso.wav"
        t_res_p = audio_dir / f"{stem}_tres.wav"
        pos_p = audio_dir / f"{stem}_pos.wav"
        neg_p = audio_dir / f"{stem}_neg.wav"

        sf.write(str(mix_p), item["mixture"], SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(tgt_p), item["target"], SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(t_iso_p), res.isolated_wav, SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(t_res_p), res.residual_wav, SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(pos_p), item["pos_enrolls"][0], SAMPLE_RATE, subtype="PCM_16")
        has_neg = bool(float(item["neg_mask"][0]) > 0.5)
        if has_neg:
            sf.write(str(neg_p), item["neg_enrolls"][0], SAMPLE_RATE, subtype="PCM_16")

        records.append(
            {
                "mixture": str(mix_p),
                "target": str(tgt_p),
                "teacher_iso": str(t_iso_p),
                "teacher_res": str(t_res_p),
                "pos_enroll": str(pos_p),
                "neg_enroll": str(neg_p) if has_neg else None,
                "teacher_score": round(res.target_score, 4),
            }
        )
        if (idx + 1) % 200 == 0:
            elapsed = (time.monotonic() - t0) / 60.0
            print(f"[kd-cache] {idx+1}/{args.num_samples} processed | kept={len(records)} | {elapsed:.1f}m", flush=True)

    manifest_path = args.out_dir / "kd_cache.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"KD_CACHE_DONE kept={len(records)} path={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
