"""Behavioral tests for COLA streaming, online speaker tracking, and evaluation metrics."""

from __future__ import annotations

import numpy as np

from voicelock_ml.eval.metrics import (
    compute_sisdr_improvement,
    compute_target_absent_suppression_db,
    compute_timing_f1,
    compute_word_error_rate,
)
from voicelock_ml.streaming.ola import ChunkedOverlapAddEngine, StreamingSpec
from voicelock_ml.streaming.tracker import OnlineSpeakerTracker


def test_streaming_ola_produces_click_free_identity_reconstruction() -> None:
    spec = StreamingSpec(window_samples=8192, hop_samples=2048, lookahead_samples=2048, crossfade_samples=256)
    engine = ChunkedOverlapAddEngine(spec)
    t = np.arange(20_000, dtype=np.float32) / 16_000.0
    sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    out = engine.process_stream(sine, lambda win: win)
    assert out.shape == sine.shape
    max_err = float(np.max(np.abs(out - sine)))
    assert max_err < 1e-5, f"Boundary click/error detected: {max_err}"


def test_online_tracker_debounces_familiar_and_binds_persistent_guests() -> None:
    tracker = OnlineSpeakerTracker(
        familiar_contacts=[("mom-1", "Mom"), ("dad-1", "Dad")],
        ema_alpha=0.8,
        onset_thresh=0.55,
        release_thresh=0.35,
        onset_chunks=2,
        release_chunks=2,
        guest_cosine_thresh=0.75,
    )

    # Single-chunk spike should NOT trigger Mom (onset_chunks=2)
    s1 = tracker.update({"mom-1": 0.9, "dad-1": 0.0})
    mom = next(x for x in s1 if x.speaker_id == "mom-1")
    assert not mom.is_speaking

    # Second consecutive chunk triggers Mom
    g1_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    s2 = tracker.update({"mom-1": 0.95, "dad-1": 0.0}, residual_embeddings=[g1_emb])
    mom2 = next(x for x in s2 if x.speaker_id == "mom-1")
    guest1 = next(x for x in s2 if not x.is_familiar)
    assert mom2.is_speaking and mom2.has_been_heard
    assert guest1.label == "Guest 1"

    # Pause for 3 chunks -> Guest 1 goes quiet but stays visible; speaking again reuses Guest 1!
    for _ in range(3):
        tracker.update({"mom-1": 0.0, "dad-1": 0.0})
    s_back = tracker.update(
        {"mom-1": 0.0, "dad-1": 0.0},
        residual_embeddings=[np.array([0.98, 0.1, 0.0, 0.0], dtype=np.float32)],
    )
    guests = [x for x in s_back if not x.is_familiar]
    assert len(guests) == 1 and guests[0].label == "Guest 1" and guests[0].is_speaking

    # Clear guests removes Guest 1 while keeping Mom & Dad
    tracker.clear_guests()
    s_cleared = tracker.update({"mom-1": 0.0, "dad-1": 0.0})
    assert len(s_cleared) == 2 and all(x.is_familiar for x in s_cleared)


def test_eval_metrics_report_expected_ranges() -> None:
    rng = np.random.default_rng(7)
    tgt = rng.standard_normal(16_000).astype(np.float32) * 0.3
    noise = rng.standard_normal(16_000).astype(np.float32) * 0.3
    mix = tgt + noise
    est_good = tgt + 0.05 * noise

    assert compute_sisdr_improvement(est_good, tgt, mix) > 10.0
    assert compute_target_absent_suppression_db(mix * 0.01, mix) > 35.0
    assert compute_timing_f1(tgt, tgt) == 1.0
    assert compute_word_error_rate("Здравей, как си?", "здравей как си") == 0.0
    assert abs(compute_word_error_rate("hello world", "hello there") - 0.5) < 1e-6
