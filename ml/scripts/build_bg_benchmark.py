"""Generate the deterministic, speaker-disjoint Bulgarian cocktail-party benchmark (200 mixtures)."""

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

NUM_MIXTURES = 200
ABSENT_RATIO = 0.15
MIX_SECONDS = 5.0
ENROLL_SECONDS = 4.0


def _mix_bg_target_and_interferers(
    target_spk: str,
    intf_spks: list[str],
    by_speaker: dict[str, list[Utterance]],
    rir: np.ndarray | None,
    mix_len: int,
    enroll_len: int,
    is_absent: bool,
    sir_range_db: tuple[float, float],
    out_wav_dir: Path,
    prefix: str,
    idx: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, Utterance, Utterance, list[str]]:
    """Build target and interferer buffers using true target RMS so quiet BG voices are not buried."""
    tgt_utts = by_speaker[target_spk]
    t_idx = rng.choice(len(tgt_utts), size=2, replace=False)
    tgt_mix_utt, tgt_enr_utt = tgt_utts[int(t_idx[0])], tgt_utts[int(t_idx[1])]

    mix_buf = np.zeros(mix_len, dtype=np.float32)
    target_buf = np.zeros(mix_len, dtype=np.float32)

    if not is_absent:
        raw_t = normalize_peak(fit_or_crop(load_audio_mono(tgt_mix_utt.audio_path, SAMPLE_RATE), mix_len, rng), 0.7)
        rev_t, early_t = convolve_rir(raw_t, rir) if rir is not None else (raw_t, raw_t)
        mix_buf += rev_t
        target_buf += early_t

    ref_rms = 0.10 if is_absent else max(rms(target_buf), 1e-4)
    neg_paths: list[str] = []
    for j, spk in enumerate(intf_spks):
        utts = by_speaker[spk]
        ii = rng.choice(len(utts), size=2, replace=False)
        raw_i = normalize_peak(fit_or_crop(load_audio_mono(utts[int(ii[0])].audio_path, SAMPLE_RATE), mix_len, rng), 0.7)
        rev_i, _ = convolve_rir(raw_i, rir) if rir is not None else (raw_i, raw_i)
        # Positive target_sir_db means target is louder than the interferer.
        target_sir_db = float(rng.uniform(*sir_range_db))
        gain = (ref_rms * (10.0 ** (-target_sir_db / 20.0))) / max(rms(rev_i), 1e-7)
        mix_buf += (rev_i * gain).astype(np.float32)
        if j == 0:
            neg_wav = normalize_peak(
                fit_or_crop(load_audio_mono(utts[int(ii[1])].audio_path, SAMPLE_RATE), enroll_len, rng), 0.9
            )
            neg_p = out_wav_dir / f"{prefix}_{idx:03d}_neg.wav"
            sf.write(str(neg_p), neg_wav, SAMPLE_RATE)
            neg_paths.append(str(neg_p.resolve()))
    return mix_buf, target_buf, tgt_mix_utt, tgt_enr_utt, neg_paths


def _pick_bg_mixture(
    idx: int,
    speakers: list[str],
    by_speaker: dict[str, list[Utterance]],
    noise_paths: list[str],
    rir_paths: list[str],
    out_wav_dir: Path,
    rng: np.random.Generator,
    *,
    num_mixtures: int = NUM_MIXTURES,
    prefix: str = "bg",
    sir_range_db: tuple[float, float] = (-4.0, 4.0),
    snr_range_db: tuple[float, float] = (-2.0, 12.0),
    speaker_probs: tuple[float, float] = (0.65, 0.35),
    use_rir: bool = True,
) -> dict:
    mix_len = round(MIX_SECONDS * SAMPLE_RATE)
    enroll_len = round(ENROLL_SECONDS * SAMPLE_RATE)

    is_absent = idx < round(num_mixtures * ABSENT_RATIO)
    n_active = int(rng.choice([2, 3], p=list(speaker_probs)))
    chosen = [speakers[int(i)] for i in rng.choice(len(speakers), size=n_active + (1 if is_absent else 0), replace=False)]

    target_spk = chosen[0]
    intf_spks = chosen[1 : 1 + n_active] if is_absent else chosen[1:]
    rir = load_audio_mono(rir_paths[int(rng.integers(0, len(rir_paths)))], SAMPLE_RATE) if (use_rir and rir_paths) else None

    mix_buf, target_buf, tgt_mix_utt, tgt_enr_utt, neg_paths = _mix_bg_target_and_interferers(
        target_spk, intf_spks, by_speaker, rir, mix_len, enroll_len,
        is_absent, sir_range_db, out_wav_dir, prefix, idx, rng,
    )

    if noise_paths:
        noise = fit_or_crop(
            load_audio_mono(noise_paths[int(rng.integers(0, len(noise_paths)))], SAMPLE_RATE), mix_len, rng
        )
        mix_buf, _ = mix_at_snr(mix_buf, noise, float(rng.uniform(*snr_range_db)))

    clean_enr = normalize_peak(
        fit_or_crop(load_audio_mono(tgt_enr_utt.audio_path, SAMPLE_RATE), enroll_len, rng), 0.9
    )
    noisy_enr = clean_enr.copy()
    if noise_paths and (idx % 2 == 1):
        noise_e = fit_or_crop(
            load_audio_mono(noise_paths[int(rng.integers(0, len(noise_paths)))], SAMPLE_RATE), enroll_len, rng
        )
        noisy_enr, _ = mix_at_snr(noisy_enr, noise_e, float(rng.uniform(2.0, 10.0)))
        noisy_enr = normalize_peak(noisy_enr, 0.9)

    peak = max(float(np.max(np.abs(mix_buf))), float(np.max(np.abs(target_buf))), 1e-6)
    scale = 0.9 / peak if peak > 0.9 else 1.0
    mix_p = out_wav_dir / f"{prefix}_{idx:03d}_mix.wav"
    tgt_p = out_wav_dir / f"{prefix}_{idx:03d}_tgt.wav"
    enr_p = out_wav_dir / f"{prefix}_{idx:03d}_enr.wav"
    sf.write(str(mix_p), (mix_buf * scale).astype(np.float32), SAMPLE_RATE)
    sf.write(str(tgt_p), (target_buf * scale).astype(np.float32), SAMPLE_RATE)
    sf.write(str(enr_p), noisy_enr, SAMPLE_RATE)

    return {
        "id": f"{prefix}_cocktail_{idx:03d}",
        "language": "bg",
        "target_present": not is_absent,
        "noisy_enrollment": bool(idx % 2 == 1),
        "num_active_speakers": n_active,
        "target_speaker_id": target_spk,
        "active_speaker_ids": ([] if is_absent else [target_spk]) + intf_spks,
        "transcript": "" if is_absent else tgt_mix_utt.text,
        "mixture_path": str(mix_p.resolve()),
        "target_path": str(tgt_p.resolve()),
        "enroll_path": str(enr_p.resolve()),
        "pos_enroll_paths": [str(enr_p.resolve())],
        "neg_enroll_paths": neg_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic bg_cocktail_test (200 mixtures).")
    parser.add_argument("--bg-test-manifest", type=Path, required=True)
    parser.add_argument("--aux-paths", type=Path, required=True)
    parser.add_argument("--audio-out-dir", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, default=Path("benchmarks/bg_cocktail_test.json"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    utts = load_manifest(args.bg_test_manifest)
    by_speaker = {k: v for k, v in group_by_speaker(utts).items() if len(v) >= 2}
    speakers = sorted(by_speaker.keys())
    if len(speakers) < 4:
        raise ValueError(f"Need >=4 held-out Bulgarian speakers with >=2 utterances; got {len(speakers)}")

    aux = json.loads(args.aux_paths.read_text(encoding="utf-8"))
    noise_paths = aux.get("noises", {}).get("test", []) or aux.get("noises", {}).get("val", [])
    rir_paths = aux.get("rirs", {}).get("test", []) or aux.get("rirs", {}).get("val", [])

    args.audio_out_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)

    # Build a speaker gallery (1 clean enrollment per held-out BG speaker) for Top-1 Spk ID eval
    gallery = {spk: by_speaker[spk][0].audio_path for spk in speakers}

    rng = np.random.default_rng(args.seed)
    mixtures = [
        _pick_bg_mixture(i, speakers, by_speaker, noise_paths, rir_paths, args.audio_out_dir, rng)
        for i in range(NUM_MIXTURES)
    ]
    payload = {
        "name": "bg_cocktail_test",
        "seed": args.seed,
        "num_mixtures": len(mixtures),
        "absent_ratio": ABSENT_RATIO,
        "speaker_gallery": gallery,
        "mixtures": mixtures,
    }
    args.manifest_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] Wrote {len(mixtures)} mixtures to {args.manifest_out}")

    # Also build realistic hearing-aid Bulgarian benchmark (2 speakers, SIR -2..+6 dB, SNR +3..+12 dB)
    real_audio_dir = args.audio_out_dir.parent / "bg_realistic"
    real_audio_dir.mkdir(parents=True, exist_ok=True)
    real_manifest = args.manifest_out.parent / "realistic_bg_test.json"
    real_rng = np.random.default_rng(args.seed + 100)
    real_mixtures = [
        _pick_bg_mixture(
            i, speakers, by_speaker, noise_paths, rir_paths, real_audio_dir, real_rng,
            prefix="bg_real", sir_range_db=(-2.0, 6.0), snr_range_db=(3.0, 12.0), speaker_probs=(1.0, 0.0),
        )
        for i in range(NUM_MIXTURES)
    ]
    real_payload = {
        "name": "realistic_bg_test",
        "seed": args.seed + 100,
        "num_mixtures": len(real_mixtures),
        "absent_ratio": ABSENT_RATIO,
        "speaker_gallery": gallery,
        "mixtures": real_mixtures,
    }
    real_manifest.write_text(json.dumps(real_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] Wrote {len(real_mixtures)} realistic mixtures to {real_manifest}")


if __name__ == "__main__":
    main()
