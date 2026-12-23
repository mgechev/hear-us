"""Click-free chunked sliding-window overlap-add (COLA) streaming engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from voicelock_ml.config import (
    STREAM_HOP_SAMPLES,
    STREAM_LOOKAHEAD_SAMPLES,
    STREAM_WINDOW_SAMPLES,
)

WindowProcessor = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class StreamingSpec:
    """Sliding context window, chunk hop, lookahead, and crossfade length (in samples)."""

    window_samples: int = STREAM_WINDOW_SAMPLES  # 1.6 s
    hop_samples: int = STREAM_HOP_SAMPLES        # 320 ms
    lookahead_samples: int = STREAM_LOOKAHEAD_SAMPLES  # 320 ms
    crossfade_samples: int = 512                 # 32 ms raised-cosine crossfade


class ChunkedOverlapAddEngine:
    """Processes continuous audio in chunked sliding windows with zero boundary clicks."""

    def __init__(self, spec: StreamingSpec | None = None) -> None:
        self.spec = spec or StreamingSpec()
        if self.spec.hop_samples + self.spec.lookahead_samples > self.spec.window_samples:
            raise ValueError("hop + lookahead must not exceed window_samples")
        if self.spec.crossfade_samples > self.spec.hop_samples:
            raise ValueError("crossfade_samples must not exceed hop_samples")
        self._fade_in, self._fade_out = self._make_raised_cosine(self.spec.crossfade_samples)
        self.reset()

    @staticmethod
    def _make_raised_cosine(length: int) -> tuple[np.ndarray, np.ndarray]:
        t = np.linspace(0.0, np.pi, length, endpoint=False, dtype=np.float32)
        fade_in = 0.5 * (1.0 - np.cos(t))
        return fade_in, (1.0 - fade_in)

    def reset(self) -> None:
        """Clear internal ring buffer and overlap tail state."""
        self._ring = np.zeros(self.spec.window_samples, dtype=np.float32)
        self._prev_tail = np.zeros(self.spec.crossfade_samples, dtype=np.float32)
        self._initialized = False

    def process_chunk(self, chunk: np.ndarray, processor: WindowProcessor) -> np.ndarray:
        """Ingest one hop-sized chunk [hop_samples] and emit click-free isolated chunk."""
        hop = self.spec.hop_samples
        if len(chunk) != hop:
            raise ValueError(f"Expected chunk of length {hop}, got {len(chunk)}")

        self._ring = np.roll(self._ring, -hop)
        self._ring[-hop:] = chunk.astype(np.float32)

        processed_window = processor(self._ring.copy())
        if len(processed_window) != self.spec.window_samples:
            raise ValueError("Processor must preserve window length")

        # Extract the region ending just before the lookahead tail
        end_idx = self.spec.window_samples - self.spec.lookahead_samples
        start_idx = end_idx - hop
        xf = self.spec.crossfade_samples
        body = processed_window[start_idx:end_idx].copy()

        if self._initialized and xf > 0:
            body[:xf] = self._prev_tail * self._fade_out + body[:xf] * self._fade_in

        # Save the next xf samples from the lookahead boundary for seamless next-chunk blend
        if xf > 0:
            self._prev_tail = processed_window[end_idx : end_idx + xf].copy()
        self._initialized = True
        return body

    def process_stream(self, audio: np.ndarray, processor: WindowProcessor) -> np.ndarray:
        """Process an arbitrary-length 1-D waveform through chunked streaming and align output."""
        self.reset()
        hop = self.spec.hop_samples
        lookahead = self.spec.lookahead_samples
        orig_len = len(audio)

        # Pad tail with lookahead + full hop multiple so final samples are flushed
        total_in = orig_len + lookahead
        pad_rem = (hop - (total_in % hop)) % hop
        padded = np.pad(audio.astype(np.float32), (0, lookahead + pad_rem))

        chunks = [
            self.process_chunk(padded[i : i + hop], processor)
            for i in range(0, len(padded), hop)
        ]
        streamed = np.concatenate(chunks, axis=0)
        # Compensate for the exact algorithmic lookahead delay
        return streamed[lookahead : lookahead + orig_len]
