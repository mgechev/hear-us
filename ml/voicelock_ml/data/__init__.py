"""Data pipeline: speaker-disjoint manifests, RIR/noise augmentation, and dynamic mixing."""

from voicelock_ml.data.manifest import (
    SpeakerLeakageError,
    Utterance,
    assert_zero_speaker_leakage,
    load_manifest,
    save_manifest,
    split_speakers_disjoint,
)

__all__ = [
    "SpeakerLeakageError",
    "Utterance",
    "assert_zero_speaker_leakage",
    "load_manifest",
    "save_manifest",
    "split_speakers_disjoint",
]
