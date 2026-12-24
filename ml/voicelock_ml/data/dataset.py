"""PyTorch Dataset wrappers for dynamic curriculum training and fixed benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from voicelock_ml.config import DEFAULT_ENROLL_SEC, SAMPLE_RATE
from voicelock_ml.data.augment import fit_or_crop, normalize_peak
from voicelock_ml.data.mixer import DynamicMixtureGenerator, load_audio_mono


class DynamicTSEDataset(Dataset):
    """Epoch-indexed dynamic mixture dataset wrapping DynamicMixtureGenerator."""

    def __init__(
        self,
        generator: DynamicMixtureGenerator,
        epoch_size: int,
        base_seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        self._generator = generator
        self._epoch_size = epoch_size
        self._base_seed = base_seed
        self._deterministic = deterministic
        # Shared-memory tensor so set_epoch() propagates across persistent DataLoader workers (fork & spawn).
        self._epoch = torch.zeros(1, dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed so each training epoch draws fresh dynamic mixtures across all workers."""
        self._epoch[0] = int(epoch)

    def __len__(self) -> int:
        return self._epoch_size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        seed = self._base_seed + index if self._deterministic else (
            self._base_seed + int(self._epoch[0].item()) * 1_000_003 + index
        )
        rng = np.random.default_rng(seed)
        sample = self._generator.sample(rng)
        return {k: torch.from_numpy(v) for k, v in sample.items()}


class BenchmarkManifestDataset(Dataset):
    """Deterministic benchmark dataset loaded from a JSON manifest file."""

    def __init__(
        self,
        manifest_path: str | Path,
        enroll_sec: float = DEFAULT_ENROLL_SEC,
    ) -> None:
        source = Path(manifest_path)
        with source.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self._items: list[dict[str, Any]] = payload["mixtures"] if isinstance(payload, dict) else payload
        self._enroll_len = round(enroll_sec * SAMPLE_RATE)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self._items[index]
        rng = np.random.default_rng(index)
        mixture = load_audio_mono(item["mixture_path"], SAMPLE_RATE)
        target = (
            load_audio_mono(item["target_path"], SAMPLE_RATE)
            if item.get("target_path")
            else np.zeros_like(mixture)
        )
        pos_paths = item.get("pos_enroll_paths") or [item["enroll_path"]]
        pos_enrolls = np.stack(
            [
                normalize_peak(fit_or_crop(load_audio_mono(p, SAMPLE_RATE), self._enroll_len, rng), 0.9)
                for p in pos_paths
            ],
            axis=0,
        )
        neg_paths = item.get("neg_enroll_paths") or []
        neg_enrolls = (
            np.stack(
                [
                    normalize_peak(fit_or_crop(load_audio_mono(p, SAMPLE_RATE), self._enroll_len, rng), 0.9)
                    for p in neg_paths
                ],
                axis=0,
            )
            if neg_paths
            else np.zeros((1, self._enroll_len), dtype=np.float32)
        )
        neg_mask = np.ones(len(neg_paths), dtype=np.float32) if neg_paths else np.zeros(1, dtype=np.float32)
        return {
            "id": item["id"],
            "mixture": torch.from_numpy(mixture),
            "target": torch.from_numpy(target),
            "pos_enrolls": torch.from_numpy(pos_enrolls),
            "pos_mask": torch.ones(len(pos_paths), dtype=torch.float32),
            "neg_enrolls": torch.from_numpy(neg_enrolls),
            "neg_mask": torch.from_numpy(neg_mask),
            "target_present": torch.tensor(float(item.get("target_present", True)), dtype=torch.float32),
            "transcript": item.get("transcript", ""),
            "language": item.get("language", "en"),
            "target_speaker_id": item.get("target_speaker_id", ""),
        }
