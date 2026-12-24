"""Behavioral tests for speaker-disjoint splits, DSP augmentations, and dynamic mixer."""

from __future__ import annotations

import numpy as np
import pytest

from voicelock_ml.data.augment import (
    apply_gain_and_soft_clip,
    apply_mic_eq_coloration,
    convolve_rir,
    mix_at_snr,
    normalize_peak,
)
from voicelock_ml.data.manifest import (
    SpeakerLeakageError,
    Utterance,
    assert_zero_speaker_leakage,
    split_speakers_disjoint,
)
from voicelock_ml.data.mixer import CurriculumStageConfig, DynamicMixtureGenerator


def _make_utterances(n_speakers: int = 20, utts_per_spk: int = 3) -> list[Utterance]:
    records: list[Utterance] = []
    for s in range(n_speakers):
        lang = "bg" if s % 3 == 0 else "en"
        corpus = "fleurs_bg" if lang == "bg" else "librispeech"
        for u in range(utts_per_spk):
            records.append(
                Utterance(
                    utterance_id=f"{corpus}_{s}_{u}",
                    speaker_id=f"spk_{s}",
                    language=lang,
                    corpus=corpus,
                    audio_path=f"/fake/{corpus}_{s}_{u}.wav",
                    duration_sec=4.0,
                )
            )
    return records


def test_should_partition_speakers_with_zero_leakage() -> None:
    records = _make_utterances(30, 3)
    splits = split_speakers_disjoint(records, val_ratio=0.15, test_ratio=0.15, seed=7)

    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["test"]) > 0
    assert_zero_speaker_leakage(splits)


def test_should_raise_speaker_leakage_error_when_speaker_crosses_splits() -> None:
    u1 = Utterance("a1", "spk_1", "en", "ls", "/a1.wav", 3.0, split="train")
    u2 = Utterance("a2", "spk_1", "en", "ls", "/a2.wav", 3.0, split="test")

    with pytest.raises(SpeakerLeakageError):
        assert_zero_speaker_leakage({"train": [u1], "test": [u2]})


def test_should_preserve_input_immutability_across_augmentations() -> None:
    rng = np.random.default_rng(0)
    clean = rng.standard_normal(16_000).astype(np.float32) * 0.2
    noise = rng.standard_normal(16_000).astype(np.float32) * 0.2
    rir = np.zeros(1000, dtype=np.float32)
    rir[20] = 1.0
    rir[200] = 0.3

    clean_before = clean.copy()
    _ = normalize_peak(clean)
    _ = mix_at_snr(clean, noise, 5.0)
    _ = convolve_rir(clean, rir)
    _ = apply_mic_eq_coloration(clean, rng)
    _ = apply_gain_and_soft_clip(clean, rng)

    np.testing.assert_array_equal(clean, clean_before)


def test_should_generate_absent_single_and_multitarget_mixtures() -> None:
    records = _make_utterances(12, 3)

    def fake_loader(path: str, sr: int) -> np.ndarray:
        seed = abs(hash(path)) % (2**31)
        return np.random.default_rng(seed).standard_normal(sr * 3).astype(np.float32) * 0.1

    cfg = CurriculumStageConfig(
        stage=2,
        mix_sec=1.5,
        enroll_sec=1.0,
        target_k_probs=(0.25, 0.25, 0.25, 0.25),
        neg_prompt_prob=1.0,
    )
    gen = DynamicMixtureGenerator(records, config=cfg, loader=fake_loader)
    rng = np.random.default_rng(99)

    seen_absent = False
    seen_present = False
    for _ in range(24):
        item = gen.sample(rng)
        assert item["mixture"].shape == (24_000,)
        assert item["target"].shape == (24_000,)
        if item["target_present"] < 0.5:
            seen_absent = True
            assert float(np.max(np.abs(item["target"]))) == 0.0
        else:
            seen_present = True
            assert float(np.max(np.abs(item["target"]))) > 0.0
    assert seen_absent and seen_present


def _deterministic_fake_loader(path: str, sr: int) -> np.ndarray:
    seed = abs(hash(path)) % (2**31)
    return np.random.default_rng(seed).standard_normal(sr * 2).astype(np.float32) * 0.1


def test_should_advance_dynamic_dataset_seed_across_persistent_workers() -> None:
    from torch.utils.data import DataLoader
    from voicelock_ml.data.dataset import DynamicTSEDataset

    records = _make_utterances(8, 3)
    cfg = CurriculumStageConfig(stage=1, mix_sec=1.0, enroll_sec=1.0)
    ds = DynamicTSEDataset(DynamicMixtureGenerator(records, config=cfg, loader=_deterministic_fake_loader), epoch_size=4)
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=2, persistent_workers=True)

    ds.set_epoch(1)
    ep1 = next(iter(loader))["mixture"].clone()
    ds.set_epoch(2)
    ep2 = next(iter(loader))["mixture"].clone()
    assert not np.allclose(ep1.numpy(), ep2.numpy())
