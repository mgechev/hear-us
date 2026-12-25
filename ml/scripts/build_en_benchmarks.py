"""Generate deterministic held-out English SOTA benchmark manifests (Libri2Mix-noisy, WHAMR!, Pos/Neg)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.augment import convolve_rir, fit_or_crop, mix_at_snr, normalize_peak, rms
from voicelock_ml.data.manifest import Utterance, group_by_speaker, load_manifest
from voicelock_ml.data.mixer import load_audio_mono

MIX_SEC = 4.0
ENROLL_SEC = 4.0


def _build_single_benchmark(
    name: str,
    speakers: list[str],
    by_speaker: dict[str, list[Utterance]],
    noise_paths: list[str],
    rir_paths: list[str],
    out_wav_dir: Path,
    num_mixtures: int,
    use_rir: bool,
    noisy_enroll: bool,
    seed: int,
    target_sir_range_db: tuple[float, float] = (-5.0, 5.0),
    noise_snr_range_db: tuple[float, float] = (-3.0, 10.0),
) -> dict:
    rng = np.random.default_rng(seed)
    mix_len = round(MIX_SEC * SAMPLE_RATE)
    enroll_len = round(ENROLL_SEC * SAMPLE_RATE)
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    items = []

    for idx in range(num_mixtures):
        pair = [speakers[int(i)] for i in rng.choice(len(speakers), size=2, replace=False)]
        tgt_spk, int_spk = pair[0], pair[1]
        t_utts, i_utts = by_speaker[tgt_spk], by_speaker[int_spk]
        ti = rng.choice(len(t_utts), size=2, replace=False)
        ii = rng.choice(len(i_utts), size=2, replace=False)

        raw_t = fit_or_crop(load_audio_mono(t_utts[int(ti[0])].audio_path, SAMPLE_RATE), mix_len, rng)
        raw_i = fit_or_crop(load_audio_mono(i_utts[int(ii[0])].audio_path, SAMPLE_RATE), mix_len, rng)

        if use_rir and rir_paths:
            rir_t = load_audio_mono(rir_paths[int(rng.integers(0, len(rir_paths)))], SAMPLE_RATE)
            rir_i = load_audio_mono(rir_paths[int(rng.integers(0, len(rir_paths)))], SAMPLE_RATE)
            rev_t, target = convolve_rir(raw_t, rir_t)
            rev_i, _ = convolve_rir(raw_i, rir_i)
        else:
            rev_t, target, rev_i = raw_t, raw_t, raw_i

        # Positive target_sir_db means target speaker is louder than interferer.
        target_sir_db = float(rng.uniform(*target_sir_range_db))
        gain_i = (max(rms(rev_t), 1e-6) * (10.0 ** (-target_sir_db / 20.0))) / max(rms(rev_i), 1e-6)
        mix = (rev_t + rev_i * gain_i).astype(np.float32)

        if noise_paths:
            noise = fit_or_crop(
                load_audio_mono(noise_paths[int(rng.integers(0, len(noise_paths)))], SAMPLE_RATE),
                mix_len,
                rng,
            )
            mix, _ = mix_at_snr(mix, noise, float(rng.uniform(*noise_snr_range_db)))

        enr = normalize_peak(
            fit_or_crop(load_audio_mono(t_utts[int(ti[1])].audio_path, SAMPLE_RATE), enroll_len, rng), 0.9
        )
        neg = normalize_peak(
            fit_or_crop(load_audio_mono(i_utts[int(ii[1])].audio_path, SAMPLE_RATE), enroll_len, rng), 0.9
        )
        if noisy_enroll:
            enr, _ = mix_at_snr(enr, neg, float(rng.uniform(0.0, 6.0)))
            if noise_paths:
                n_e = fit_or_crop(
                    load_audio_mono(noise_paths[int(rng.integers(0, len(noise_paths)))], SAMPLE_RATE),
                    enroll_len,
                    rng,
                )
                enr, _ = mix_at_snr(enr, n_e, float(rng.uniform(2.0, 10.0)))
            enr = normalize_peak(enr, 0.9)

        peak = max(float(np.max(np.abs(mix))), float(np.max(np.abs(target))), 1e-6)
        scale = 0.9 / peak if peak > 0.9 else 1.0
        mix_p = out_wav_dir / f"{name}_{idx:03d}_mix.wav"
        tgt_p = out_wav_dir / f"{name}_{idx:03d}_tgt.wav"
        enr_p = out_wav_dir / f"{name}_{idx:03d}_enr.wav"
        neg_p = out_wav_dir / f"{name}_{idx:03d}_neg.wav"
        sf.write(str(mix_p), (mix * scale).astype(np.float32), SAMPLE_RATE)
        sf.write(str(tgt_p), (target * scale).astype(np.float32), SAMPLE_RATE)
        sf.write(str(enr_p), enr, SAMPLE_RATE)
        sf.write(str(neg_p), neg, SAMPLE_RATE)

        items.append(
            {
                "id": f"{name}_{idx:03d}",
                "language": "en",
                "target_present": True,
                "target_speaker_id": tgt_spk,
                "transcript": t_utts[int(ti[0])].text,
                "mixture_path": str(mix_p.resolve()),
                "target_path": str(tgt_p.resolve()),
                "enroll_path": str(enr_p.resolve()),
                "pos_enroll_paths": [str(enr_p.resolve())],
                "neg_enroll_paths": [str(neg_p.resolve())] if noisy_enroll else [],
            }
        )
    return {"name": name, "seed": seed, "num_mixtures": len(items), "mixtures": items}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build held-out EN benchmarks from test-clean.")
    parser.add_argument("--en-test-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, required=True)
    parser.add_argument("--audio-out-root", type=Path, required=True)
    parser.add_argument("--manifests-out-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--num-mixtures", type=int, default=200)
    args = parser.parse_args()

    utts = load_manifest(args.en_test_manifest)
    by_speaker = {k: v for k, v in group_by_speaker(utts).items() if len(v) >= 2}
    speakers = sorted(by_speaker.keys())
    aux = json.loads(args.aux_paths.read_text(encoding="utf-8"))
    noises = aux.get("noises", {}).get("test", []) or aux.get("noises", {}).get("val", [])
    rirs = aux.get("rirs", {}).get("test", []) or aux.get("rirs", {}).get("val", [])

    args.manifests_out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("libri2mix_noisy_test", False, False, 1001, (-5.0, 5.0), (-3.0, 10.0)),
        ("whamr_test", True, False, 1002, (-5.0, 5.0), (-3.0, 10.0)),
        ("noisy_pos_neg_test", True, True, 1003, (-5.0, 5.0), (-3.0, 10.0)),
        ("realistic_en_test", True, False, 1004, (-2.0, 6.0), (3.0, 12.0)),
    ]
    for name, use_rir, noisy_enr, seed, sir_rng, snr_rng in specs:
        payload = _build_single_benchmark(
            name,
            speakers,
            by_speaker,
            noises,
            rirs,
            args.audio_out_root / name,
            args.num_mixtures,
            use_rir=use_rir,
            noisy_enroll=noisy_enr,
            seed=seed,
            target_sir_range_db=sir_rng,
            noise_snr_range_db=snr_rng,
        )
        out_path = args.manifests_out_dir / f"{name}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[done] Wrote {len(payload['mixtures'])} mixtures -> {out_path}")


if __name__ == "__main__":
    main()
