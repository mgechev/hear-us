"""Fast parallel downloader & speaker-disjoint manifest builder for EN + BG + RIR + WHAM + REAL-TSE."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.manifest import (
    Utterance,
    assert_zero_speaker_leakage,
    save_manifest,
    split_speakers_disjoint,
)

AUX_URLS = {
    "rirs_noises": "https://openslr.elda.org/resources/28/rirs_noises.zip",
    "wham_noise": "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip",
}

CV_BG_FILES = [
    "audio/bg/train/bg_train_0.tar",
    "audio/bg/dev/bg_dev_0.tar",
    "audio/bg/test/bg_test_0.tar",
    "transcript/bg/train.tsv",
    "transcript/bg/dev.tsv",
    "transcript/bg/test.tsv",
]

FLEURS_BG_FILES = [
    "data/bg_bg/audio/train.tar.gz",
    "data/bg_bg/audio/dev.tar.gz",
    "data/bg_bg/train.tsv",
    "data/bg_bg/dev.tsv",
]


def _download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    done_marker = dest.parent / f".done_{dest.name}"
    if done_marker.exists() and dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[download] {url} -> {dest}", flush=True)
    subprocess.run(["curl", "-sSL", "-C", "-", "--retry", "5", "-o", str(dest), url], check=True)
    done_marker.write_text("ok", encoding="utf-8")
    return dest


def _extract_and_cleanup(archive: Path, out_dir: Path, remove_archive: bool = True) -> None:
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
    if remove_archive and archive.exists():
        archive.unlink()


def _extract_librispeech_parquet_shard(
    repo_file: str,
    target_split: str,
    out_flac_dir: Path,
) -> list[Utterance]:
    from huggingface_hub import hf_hub_download

    local_pq = Path(hf_hub_download("openslr/librispeech_asr", repo_file, repo_type="dataset"))
    table = pq.read_table(local_pq, columns=["id", "speaker_id", "text", "audio"])
    ids = table["id"].to_pylist()
    spks = table["speaker_id"].to_pylist()
    texts = table["text"].to_pylist()
    audios = table["audio"].to_pylist()

    records: list[Utterance] = []
    for utt_id, spk_id, text, aud in zip(ids, spks, texts, audios):
        spk_str = str(spk_id)
        dst = out_flac_dir / target_split / spk_str / f"{utt_id}.flac"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(aud["bytes"])
        info = sf.info(str(dst))
        if info.duration < 2.0:
            continue
        records.append(
            Utterance(
                utterance_id=f"ls_{utt_id}",
                speaker_id=spk_str,
                language="en",
                corpus="librispeech",
                audio_path=str(dst.resolve()),
                duration_sec=float(info.duration),
                text=str(text or "").strip(),
                split=target_split,
            )
        )
    return records


def _prepare_librispeech_hf(data_root: Path, mode: str) -> dict[str, list[Utterance]]:
    from huggingface_hub import HfApi

    api = HfApi()
    all_files = api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
    prefix_map = [
        ("clean/validation/", "val"),
        ("clean/test/", "test"),
        ("clean/train.100/", "train"),
    ]
    if mode == "full":
        prefix_map.append(("clean/train.360/", "train"))

    jobs: list[tuple[str, str]] = []
    for prefix, split in prefix_map:
        shards = sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))
        jobs.extend((s, split) for s in shards)

    print(f"[librispeech_hf] Downloading & extracting {len(jobs)} Parquet shards...", flush=True)
    out_dir = data_root / "librispeech_flac"
    en_splits: dict[str, list[Utterance]] = {"train": [], "val": [], "test": []}

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(lambda j: _extract_librispeech_parquet_shard(j[0], j[1], out_dir), jobs)
        )
    for (_, split), recs in zip(jobs, results):
        en_splits[split].extend(recs)
    print(f"[librispeech_hf] Done: { {k: len(v) for k, v in en_splits.items()} }", flush=True)
    return en_splits


def _convert_mp3_to_wav16k(task: tuple[Path, Path]) -> tuple[Path, float]:
    src, dst = task
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE), str(dst)],
            check=True,
        )
    info = sf.info(str(dst))
    return dst, float(info.duration)


def _prepare_common_voice_bg(data_root: Path) -> list[Utterance]:
    from huggingface_hub import hf_hub_download

    cv_dir = data_root / "cv22_bg"
    cv_wav = cv_dir / "wav16k"
    downloaded: dict[str, Path] = {}
    for rel in CV_BG_FILES:
        local = Path(
            hf_hub_download(
                repo_id="fsicoli/common_voice_22_0",
                repo_type="dataset",
                filename=rel,
                local_dir=str(cv_dir / "hf"),
            )
        )
        downloaded[rel] = local
        if rel.endswith(".tar"):
            _extract_and_cleanup(local, cv_dir / "clips", remove_archive=False)

    mp3_index = {p.name: p for p in (cv_dir / "clips").rglob("*.mp3")}
    rows: list[tuple[str, str, str, Path, Path]] = []
    seen_clips: set[str] = set()
    for split_tsv in ("train.tsv", "dev.tsv", "test.tsv"):
        tsv_path = downloaded[f"transcript/bg/{split_tsv}"]
        with tsv_path.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                clip_name = Path(row["path"]).name
                if clip_name in seen_clips or clip_name not in mp3_index:
                    continue
                seen_clips.add(clip_name)
                wav_dst = cv_wav / f"{Path(clip_name).stem}.wav"
                rows.append((row["client_id"].strip(), Path(clip_name).stem, row.get("sentence", "").strip(), mp3_index[clip_name], wav_dst))

    print(f"[cv22_bg] Converting {len(rows)} Bulgarian clips to 16 kHz WAV...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_convert_mp3_to_wav16k, [(r[3], r[4]) for r in rows]))

    records: list[Utterance] = []
    for (client_id, stem, sentence, _, _), (wav_path, dur) in zip(rows, results):
        if dur < 1.8:
            continue
        records.append(
            Utterance(
                utterance_id=f"cv22bg_{stem}",
                speaker_id=client_id,
                language="bg",
                corpus="cv22_bg",
                audio_path=str(wav_path.resolve()),
                duration_sec=dur,
                text=sentence,
                split="train",
            )
        )
    return records


def _prepare_fleurs_bg_train_extra(data_root: Path) -> list[Utterance]:
    """Download FLEURS bg_bg train+dev as extra Bulgarian training diversity (train-only)."""
    from huggingface_hub import hf_hub_download

    fl_dir = data_root / "fleurs_bg"
    for rel in FLEURS_BG_FILES:
        local = Path(
            hf_hub_download(
                repo_id="google/fleurs",
                repo_type="dataset",
                filename=rel,
                local_dir=str(fl_dir / "hf"),
            )
        )
        if rel.endswith(".tar.gz"):
            _extract_and_cleanup(local, fl_dir / "audio", remove_archive=False)

    wav_index = {p.name: p for p in (fl_dir / "audio").rglob("*.wav")}
    records: list[Utterance] = []
    for split_name in ("train", "dev"):
        tsv = fl_dir / "hf" / "data" / "bg_bg" / f"{split_name}.tsv"
        if not tsv.exists():
            continue
        for idx, line in enumerate(tsv.read_text(encoding="utf-8").splitlines()):
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            wav_p = wav_index.get(parts[1].strip())
            if not wav_p:
                continue
            info = sf.info(str(wav_p))
            if info.duration < 2.0:
                continue
            records.append(
                Utterance(
                    utterance_id=f"fleursbg_{split_name}_{idx:05d}",
                    speaker_id=f"fleurs_{split_name}_{idx // 3}",
                    language="bg",
                    corpus="fleurs_bg",
                    audio_path=str(wav_p.resolve()),
                    duration_sec=float(info.duration),
                    text=parts[2].strip(),
                    split="train",
                )
            )
    return records


def _collect_aux_paths(data_root: Path) -> dict[str, dict[str, list[str]]]:
    rir_dir = data_root / "rirs_noises" / "RIRS_NOISES"
    wham_dir = data_root / "wham_noise" / "wham_noise"
    rirs = sorted(str(p.resolve()) for p in (rir_dir / "simulated_rirs").rglob("*.wav")) if rir_dir.exists() else []
    real_rirs = (
        sorted(str(p.resolve()) for p in (rir_dir / "real_rirs_isotropic_noises").rglob("*.wav") if "rir" in p.name.lower())
        if rir_dir.exists()
        else []
    )
    noises_tr = sorted(str(p.resolve()) for p in (wham_dir / "tr").rglob("*.wav")) if (wham_dir / "tr").exists() else []
    noises_cv = sorted(str(p.resolve()) for p in (wham_dir / "cv").rglob("*.wav")) if (wham_dir / "cv").exists() else []
    noises_tt = sorted(str(p.resolve()) for p in (wham_dir / "tt").rglob("*.wav")) if (wham_dir / "tt").exists() else []
    point_noises = sorted(str(p.resolve()) for p in (rir_dir / "pointsource_noises").rglob("*.wav")) if rir_dir.exists() else []

    all_rirs = rirs + real_rirs
    n_r = len(all_rirs)
    r_test = max(1, int(n_r * 0.10)) if n_r >= 10 else 0
    r_val = max(1, int(n_r * 0.10)) if n_r >= 10 else 0
    return {
        "rirs": {"test": all_rirs[:r_test], "val": all_rirs[r_test : r_test + r_val], "train": all_rirs[r_test + r_val :]},
        "noises": {
            "train": noises_tr + point_noises,
            "val": noises_cv or point_noises[:20],
            "test": noises_tt or point_noises[20:40],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VoiceLock speaker-disjoint manifests.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--mode", choices=["lite", "full"], default="full")
    parser.add_argument("--download-realtse", action="store_true")
    args = parser.parse_args()

    raw_dir = args.data_root / "raw"
    manifest_dir = args.data_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # Download RIRs + WHAM! noise in background threads while HF LibriSpeech + BG run!
    aux_jobs = [
        (AUX_URLS["rirs_noises"], raw_dir / "rirs_noises.zip"),
        (AUX_URLS["wham_noise"], raw_dir / "wham_noise.zip"),
    ]
    with ThreadPoolExecutor(max_workers=2) as aux_pool:
        aux_futs = [aux_pool.submit(_download_url, url, dst) for url, dst in aux_jobs]
        en_splits = _prepare_librispeech_hf(args.data_root, args.mode)
        cv_bg = _prepare_common_voice_bg(args.data_root)
        fleurs_train = _prepare_fleurs_bg_train_extra(args.data_root)
        for fut in aux_futs:
            fut.result()

    _extract_and_cleanup(raw_dir / "rirs_noises.zip", args.data_root / "rirs_noises")
    _extract_and_cleanup(raw_dir / "wham_noise.zip", args.data_root / "wham_noise")

    bg_splits = split_speakers_disjoint(cv_bg, val_ratio=0.12, test_ratio=0.15, seed=42)
    bg_splits["train"] = bg_splits["train"] + fleurs_train

    combined = {k: en_splits[k] + bg_splits[k] for k in ("train", "val", "test")}
    assert_zero_speaker_leakage(en_splits)
    assert_zero_speaker_leakage(bg_splits)
    assert_zero_speaker_leakage(combined)

    for split_name in ("train", "val", "test"):
        save_manifest(combined[split_name], manifest_dir / f"all_{split_name}.jsonl")
        save_manifest(en_splits[split_name], manifest_dir / f"en_{split_name}.jsonl")
        save_manifest(bg_splits[split_name], manifest_dir / f"bg_{split_name}.jsonl")

    aux = _collect_aux_paths(args.data_root)
    (manifest_dir / "aux_paths.json").write_text(json.dumps(aux, indent=2), encoding="utf-8")

    if args.download_realtse:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="REAL-TSE/REAL-T",
            repo_type="dataset",
            allow_patterns=["REAL-T-dev/**"],
            local_dir=str(args.data_root / "real_tse"),
        )

    print(
        "[M0_DATA_DONE] Zero leakage verified.",
        {"en": {k: len(v) for k, v in en_splits.items()}, "bg": {k: len(v) for k, v in bg_splits.items()}},
        {"rirs": {k: len(v) for k, v in aux["rirs"].items()}, "noises": {k: len(v) for k, v in aux["noises"].items()}},
        flush=True,
    )


if __name__ == "__main__":
    main()
