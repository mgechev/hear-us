"""Download open EN + BG + noise + RIR + REAL-TSE corpora and build speaker-disjoint manifests."""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.manifest import (
    Utterance,
    assert_zero_speaker_leakage,
    save_manifest,
    split_speakers_disjoint,
)

OPENSLR_URLS = {
    "dev-clean": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test-clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
    "train-clean-100": "https://www.openslr.org/resources/12/train-clean-100.tar.gz",
    "train-clean-360": "https://www.openslr.org/resources/12/train-clean-360.tar.gz",
    "rirs_noises": "https://www.openslr.org/resources/28/rirs_noises.zip",
    "wham_noise": "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip",
}


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[download] {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _extract_archive(archive: Path, out_dir: Path) -> None:
    marker = out_dir / f".extracted_{archive.name}"
    if marker.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(out_dir)
    else:
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")


def _index_librispeech(root: Path, split_name: str, target_split: str) -> list[Utterance]:
    split_dir = root / "LibriSpeech" / split_name
    if not split_dir.exists():
        return []
    transcripts: dict[str, str] = {}
    for trans_file in split_dir.rglob("*.trans.txt"):
        for line in trans_file.read_text(encoding="utf-8").splitlines():
            parts = line.split(" ", 1)
            if len(parts) == 2:
                transcripts[parts[0]] = parts[1].strip()

    records: list[Utterance] = []
    for flac in sorted(split_dir.rglob("*.flac")):
        utt_id = flac.stem
        speaker_id = flac.parents[1].name
        info = sf.info(str(flac))
        if info.duration < 2.0:
            continue
        records.append(
            Utterance(
                utterance_id=f"ls_{utt_id}",
                speaker_id=speaker_id,
                language="en",
                corpus="librispeech",
                audio_path=str(flac.resolve()),
                duration_sec=float(info.duration),
                text=transcripts.get(utt_id, ""),
                split=target_split,
            )
        )
    return records


def _export_hf_audio_split(
    dataset_name: str,
    config_name: str,
    hf_split: str,
    corpus: str,
    language: str,
    out_audio_dir: Path,
    speaker_col: str,
    text_col: str,
    max_items: int | None = None,
) -> list[Utterance]:
    from datasets import load_dataset

    out_audio_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_name, config_name, split=hf_split)
    records: list[Utterance] = []
    limit = min(len(ds), max_items) if max_items else len(ds)

    for idx in range(limit):
        row = ds[idx]
        audio = row["audio"]
        arr = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio["sampling_rate"])
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != SAMPLE_RATE:
            gcd = int(np.gcd(sr, SAMPLE_RATE))
            arr = resample_poly(arr, SAMPLE_RATE // gcd, sr // gcd).astype(np.float32)
        dur = len(arr) / float(SAMPLE_RATE)
        if dur < 2.0:
            continue
        utt_id = f"{corpus}_{hf_split}_{idx:06d}"
        wav_path = out_audio_dir / f"{utt_id}.wav"
        if not wav_path.exists():
            sf.write(str(wav_path), arr, SAMPLE_RATE)
        records.append(
            Utterance(
                utterance_id=utt_id,
                speaker_id=str(row.get(speaker_col, f"anon_{idx}")),
                language=language,
                corpus=corpus,
                audio_path=str(wav_path.resolve()),
                duration_sec=dur,
                text=str(row.get(text_col, "")),
                split="train",
            )
        )
    return records


def _collect_noise_and_rirs(data_root: Path) -> dict[str, list[str]]:
    rir_dir = data_root / "rirs_noises" / "RIRS_NOISES"
    wham_dir = data_root / "wham_noise" / "wham_noise"
    rirs = sorted(str(p.resolve()) for p in (rir_dir / "simulated_rirs").rglob("*.wav")) if rir_dir.exists() else []
    real_rirs = sorted(str(p.resolve()) for p in (rir_dir / "real_rirs_isotropic_noises").rglob("*.wav")) if rir_dir.exists() else []
    noises = sorted(str(p.resolve()) for p in wham_dir.rglob("*.wav")) if wham_dir.exists() else []
    point_noises = sorted(str(p.resolve()) for p in (rir_dir / "pointsource_noises").rglob("*.wav")) if rir_dir.exists() else []
    return {
        "rirs": rirs + [p for p in real_rirs if "rir" in p.lower()],
        "noises": noises + point_noises,
    }


def _split_noise_lists(items: list[str]) -> dict[str, list[str]]:
    n = len(items)
    n_test = max(1, int(n * 0.10)) if n >= 10 else 0
    n_val = max(1, int(n * 0.10)) if n >= 10 else 0
    return {
        "test": items[:n_test],
        "val": items[n_test : n_test + n_val],
        "train": items[n_test + n_val :],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VoiceLock speaker-disjoint manifests.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["lite", "full"], default="lite")
    parser.add_argument("--skip-bg-voxpopuli", action="store_true")
    parser.add_argument("--download-realtse", action="store_true")
    args = parser.parse_args()

    raw_dir = args.data_root / "raw"
    manifest_dir = args.data_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    ls_splits = ["dev-clean", "test-clean", "train-clean-100"]
    if args.mode == "full":
        ls_splits.append("train-clean-360")

    en_splits: dict[str, list[Utterance]] = {"train": [], "val": [], "test": []}
    split_map = {"train-clean-100": "train", "train-clean-360": "train", "dev-clean": "val", "test-clean": "test"}
    for name in ls_splits:
        arc = _download_file(OPENSLR_URLS[name], raw_dir / f"{name}.tar.gz")
        _extract_archive(arc, args.data_root / "librispeech")
        en_splits[split_map[name]].extend(_index_librispeech(args.data_root / "librispeech", name, split_map[name]))

    # RIRs and WHAM! noise
    rir_arc = _download_file(OPENSLR_URLS["rirs_noises"], raw_dir / "rirs_noises.zip")
    _extract_archive(rir_arc, args.data_root / "rirs_noises")
    if args.mode == "full":
        wham_arc = _download_file(OPENSLR_URLS["wham_noise"], raw_dir / "wham_noise.zip")
        _extract_archive(wham_arc, args.data_root / "wham_noise")

    # Bulgarian corpora (FLEURS + VoxPopuli) — speaker-disjoint partitioned
    bg_records: list[Utterance] = []
    for hf_split in ("train", "validation", "test"):
        bg_records.extend(
            _export_hf_audio_split(
                "google/fleurs",
                "bg_bg",
                hf_split,
                corpus="fleurs_bg",
                language="bg",
                out_audio_dir=args.data_root / "bg_wav" / "fleurs",
                speaker_col="id",
                text_col="transcription",
            )
        )
    if not args.skip_bg_voxpopuli:
        max_vp = 2500 if args.mode == "lite" else None
        for hf_split in ("train", "validation", "test"):
            bg_records.extend(
                _export_hf_audio_split(
                    "facebook/voxpopuli",
                    "bg",
                    hf_split,
                    corpus="voxpopuli_bg",
                    language="bg",
                    out_audio_dir=args.data_root / "bg_wav" / "voxpopuli",
                    speaker_col="speaker_id",
                    text_col="normalized_text",
                    max_items=max_vp,
                )
            )

    bg_splits = split_speakers_disjoint(bg_records, val_ratio=0.10, test_ratio=0.12, seed=42)

    combined = {
        k: en_splits[k] + bg_splits[k] for k in ("train", "val", "test")
    }
    assert_zero_speaker_leakage(en_splits)
    assert_zero_speaker_leakage(bg_splits)
    assert_zero_speaker_leakage(combined)

    for split_name in ("train", "val", "test"):
        save_manifest(combined[split_name], manifest_dir / f"all_{split_name}.jsonl")
        save_manifest(en_splits[split_name], manifest_dir / f"en_{split_name}.jsonl")
        save_manifest(bg_splits[split_name], manifest_dir / f"bg_{split_name}.jsonl")

    aux = _collect_noise_and_rirs(args.data_root)
    aux_splits = {
        "rirs": _split_noise_lists(aux["rirs"]),
        "noises": _split_noise_lists(aux["noises"]),
    }
    (manifest_dir / "aux_paths.json").write_text(json.dumps(aux_splits, indent=2), encoding="utf-8")

    if args.download_realtse:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="REAL-TSE/REAL-T",
            repo_type="dataset",
            local_dir=str(args.data_root / "real_tse"),
        )

    print(
        "[done] Zero speaker leakage verified.",
        {k: len(v) for k, v in combined.items()},
        {"rirs": len(aux["rirs"]), "noises": len(aux["noises"])},
    )


if __name__ == "__main__":
    main()
