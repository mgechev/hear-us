"""Fast on-disk indexer building zero-leakage EN + BG + RIR + WHAM manifests from extracted data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf

from voicelock_ml.data.manifest import (
    Utterance,
    assert_zero_speaker_leakage,
    save_manifest,
    split_speakers_disjoint,
)


def _index_librispeech_extracted(root: Path) -> dict[str, list[Utterance]]:
    en_splits: dict[str, list[Utterance]] = {"train": [], "val": [], "test": []}
    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue
        for flac in sorted(split_dir.rglob("*.flac")):
            spk = flac.parent.name
            utt_id = flac.stem
            en_splits[split].append(
                Utterance(
                    utterance_id=f"ls_{utt_id}",
                    speaker_id=spk,
                    language="en",
                    corpus="librispeech",
                    audio_path=str(flac.resolve()),
                    duration_sec=4.0,
                    text="",
                    split=split,
                )
            )
    return en_splits


def _index_cv22_bg(cv_dir: Path) -> list[Utterance]:
    wav_dir = cv_dir / "wav16k"
    wav_index = {p.stem: p for p in wav_dir.glob("*.wav")}
    records: list[Utterance] = []
    seen: set[str] = set()
    for tsv_name in ("train.tsv", "dev.tsv", "test.tsv"):
        tsv_p = cv_dir / "hf" / "transcript" / "bg" / tsv_name
        if not tsv_p.exists():
            continue
        with tsv_p.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                stem = Path(row["path"]).stem
                if stem in seen or stem not in wav_index:
                    continue
                seen.add(stem)
                wav_p = wav_index[stem]
                info = sf.info(str(wav_p))
                if info.duration < 1.8:
                    continue
                records.append(
                    Utterance(
                        utterance_id=f"cv22bg_{stem}",
                        speaker_id=row["client_id"].strip(),
                        language="bg",
                        corpus="cv22_bg",
                        audio_path=str(wav_p.resolve()),
                        duration_sec=float(info.duration),
                        text=row.get("sentence", "").strip(),
                        split="train",
                    )
                )
    return records


def _index_fleurs_bg(fl_dir: Path) -> list[Utterance]:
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
            records.append(
                Utterance(
                    utterance_id=f"fleursbg_{split_name}_{idx:05d}",
                    speaker_id=f"fleurs_{split_name}_{idx // 3}",
                    language="bg",
                    corpus="fleurs_bg",
                    audio_path=str(wav_p.resolve()),
                    duration_sec=6.0,
                    text=parts[2].strip(),
                    split="train",
                )
            )
    return records


def _collect_aux(data_root: Path) -> dict[str, dict[str, list[str]]]:
    rir_dir = data_root / "rirs_noises" / "RIRS_NOISES"
    wham_dir = data_root / "wham_noise" / "wham_noise"
    rirs = sorted(str(p.resolve()) for p in (rir_dir / "simulated_rirs").rglob("*.wav"))
    real_rirs = sorted(
        str(p.resolve())
        for p in (rir_dir / "real_rirs_isotropic_noises").rglob("*.wav")
        if "rir" in p.name.lower()
    )
    all_rirs = rirs + real_rirs
    n_r = len(all_rirs)
    r_test = max(1, int(n_r * 0.10))
    r_val = max(1, int(n_r * 0.10))
    point = sorted(str(p.resolve()) for p in (rir_dir / "pointsource_noises").rglob("*.wav"))
    noises_tr = sorted(str(p.resolve()) for p in (wham_dir / "tr").glob("*.wav") if not p.name.startswith("._"))
    noises_cv = sorted(str(p.resolve()) for p in (wham_dir / "cv").glob("*.wav") if not p.name.startswith("._"))
    noises_tt = sorted(str(p.resolve()) for p in (wham_dir / "tt").glob("*.wav") if not p.name.startswith("._"))
    return {
        "rirs": {"test": all_rirs[:r_test], "val": all_rirs[r_test : r_test + r_val], "train": all_rirs[r_test + r_val :]},
        "noises": {"train": noises_tr + point, "val": noises_cv, "test": noises_tt},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()

    manifest_dir = args.data_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    en_splits = _index_librispeech_extracted(args.data_root / "librispeech_flac")
    cv_bg = _index_cv22_bg(args.data_root / "cv22_bg")
    bg_splits = split_speakers_disjoint(cv_bg, val_ratio=0.12, test_ratio=0.15, seed=42)
    fleurs_train = _index_fleurs_bg(args.data_root / "fleurs_bg")
    bg_splits["train"] = bg_splits["train"] + fleurs_train

    combined = {k: en_splits[k] + bg_splits[k] for k in ("train", "val", "test")}
    assert_zero_speaker_leakage(en_splits)
    assert_zero_speaker_leakage(bg_splits)
    assert_zero_speaker_leakage(combined)

    for split_name in ("train", "val", "test"):
        save_manifest(combined[split_name], manifest_dir / f"all_{split_name}.jsonl")
        save_manifest(en_splits[split_name], manifest_dir / f"en_{split_name}.jsonl")
        save_manifest(bg_splits[split_name], manifest_dir / f"bg_{split_name}.jsonl")

    aux = _collect_aux(args.data_root)
    (manifest_dir / "aux_paths.json").write_text(json.dumps(aux, indent=2), encoding="utf-8")

    print(
        "[MANIFESTS_DONE] Zero leakage verified.",
        {"en": {k: len(v) for k, v in en_splits.items()}, "bg": {k: len(v) for k, v in bg_splits.items()}},
        {"rirs": {k: len(v) for k, v in aux["rirs"].items()}, "noises": {k: len(v) for k, v in aux["noises"].items()}},
        flush=True,
    )


if __name__ == "__main__":
    main()
