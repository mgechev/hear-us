"""Speaker-disjoint manifest schema, persistence, and zero-leakage verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


class SpeakerLeakageError(ValueError):
    """Raised when any speaker appears in more than one split partition."""


@dataclass(frozen=True)
class Utterance:
    """Single clean or real-world utterance record in a JSONL manifest."""

    utterance_id: str
    speaker_id: str
    language: str
    corpus: str
    audio_path: str
    duration_sec: float
    text: str = ""
    split: str = "train"


def canonical_speaker_key(corpus: str, speaker_id: str) -> str:
    """Namespace speaker IDs by corpus so colliding numeric IDs stay distinct."""
    return f"{corpus.strip().lower()}::{speaker_id.strip()}"


def save_manifest(records: Iterable[Utterance], path: str | Path) -> int:
    """Write utterance records as JSONL and return count written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_manifest(path: str | Path) -> list[Utterance]:
    """Read JSONL utterance manifest into immutable Utterance objects."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Manifest not found: {source}")
    records: list[Utterance] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(Utterance(**json.loads(stripped)))
    return records


def group_by_speaker(records: Iterable[Utterance]) -> dict[str, list[Utterance]]:
    """Group utterances by canonical speaker key (corpus::speaker_id)."""
    grouped: dict[str, list[Utterance]] = {}
    for rec in records:
        key = canonical_speaker_key(rec.corpus, rec.speaker_id)
        grouped.setdefault(key, []).append(rec)
    return grouped


def _stable_hash_float(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_speakers_disjoint(
    records: list[Utterance],
    val_ratio: float = 0.08,
    test_ratio: float = 0.08,
    seed: int = 42,
    min_utterances_per_speaker: int = 2,
) -> dict[str, list[Utterance]]:
    """Deterministically partition utterances into speaker-disjoint train/val/test splits."""
    if not (0.0 < val_ratio + test_ratio < 0.8):
        raise ValueError("val_ratio + test_ratio must lie in (0, 0.8)")

    grouped = group_by_speaker(records)
    eligible = {
        spk: utts
        for spk, utts in grouped.items()
        if len(utts) >= min_utterances_per_speaker
    }
    ordered_speakers = sorted(eligible.keys(), key=lambda s: _stable_hash_float(s, seed))

    n_total = len(ordered_speakers)
    n_test = max(1, round(n_total * test_ratio)) if n_total >= 3 else 0
    n_val = max(1, round(n_total * val_ratio)) if n_total >= 3 else 0

    test_spks = set(ordered_speakers[:n_test])
    val_spks = set(ordered_speakers[n_test : n_test + n_val])

    splits: dict[str, list[Utterance]] = {"train": [], "val": [], "test": []}
    for spk, utts in eligible.items():
        target_split = "test" if spk in test_spks else ("val" if spk in val_spks else "train")
        splits[target_split].extend(
            Utterance(**{**asdict(u), "split": target_split}) for u in utts
        )

    assert_zero_speaker_leakage(splits)
    return splits


def assert_zero_speaker_leakage(splits: dict[str, list[Utterance]]) -> None:
    """Verify strict speaker disjointness across every pair of split partitions."""
    speaker_sets = {
        name: {canonical_speaker_key(u.corpus, u.speaker_id) for u in utts}
        for name, utts in splits.items()
    }
    names = sorted(speaker_sets.keys())
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = speaker_sets[left] & speaker_sets[right]
            if overlap:
                sample = sorted(overlap)[:5]
                raise SpeakerLeakageError(
                    f"Speaker leakage between '{left}' and '{right}': "
                    f"{len(overlap)} overlapping speakers (e.g., {sample})"
                )
