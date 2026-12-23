"""Pure DSP audio augmentation: RIR convolution, SNR mixing, mic EQ, clipping."""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve, sosfilt

from voicelock_ml.config import SAMPLE_RATE

EPS = 1e-8


def rms(signal: np.ndarray) -> float:
    """Compute root-mean-square energy of a 1-D waveform."""
    return float(np.sqrt(np.mean(np.square(signal, dtype=np.float64)) + EPS))


def normalize_peak(signal: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Return a peak-normalized copy without mutating the input."""
    max_val = float(np.max(np.abs(signal)))
    if max_val < EPS:
        return signal.astype(np.float32, copy=True)
    return (signal * (peak / max_val)).astype(np.float32)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale noise to achieve target SNR (dB) relative to clean; return (mixture, scaled_noise)."""
    clean_rms = rms(clean)
    noise_rms = rms(noise)
    if clean_rms < EPS or noise_rms < EPS:
        return clean.astype(np.float32, copy=True), np.zeros_like(clean, dtype=np.float32)
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = (noise * (target_noise_rms / noise_rms)).astype(np.float32)
    return (clean + scaled_noise).astype(np.float32), scaled_noise


def convolve_rir(
    signal: np.ndarray,
    rir: np.ndarray,
    early_ms: float = 50.0,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Convolve signal with RIR aligned to its direct path; return (reverb, early_target)."""
    if rir.size == 0 or float(np.max(np.abs(rir))) < EPS:
        copy = signal.astype(np.float32, copy=True)
        return copy, copy.copy()

    peak_idx = int(np.argmax(np.abs(rir)))
    aligned_rir = rir[peak_idx:].astype(np.float64)
    rir_norm = float(np.sqrt(np.sum(aligned_rir**2) + EPS))
    aligned_rir = aligned_rir / rir_norm

    early_samples = max(1, round(early_ms * sample_rate / 1000.0))
    early_rir = aligned_rir[:early_samples]

    reverb = fftconvolve(signal, aligned_rir, mode="full")[: len(signal)]
    early = fftconvolve(signal, early_rir, mode="full")[: len(signal)]
    return reverb.astype(np.float32), early.astype(np.float32)


def _biquad_peaking_sos(freq_hz: float, gain_db: float, q: float, fs: int) -> np.ndarray:
    """Design a single peaking EQ biquad section in scipy SOS format."""
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / fs
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_mic_eq_coloration(
    signal: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply randomized 3-band microphone frequency response coloration."""
    bands = [
        (rng.uniform(120.0, 350.0), rng.uniform(-5.0, 5.0), rng.uniform(0.7, 1.4)),
        (rng.uniform(800.0, 2400.0), rng.uniform(-4.0, 4.0), rng.uniform(0.8, 1.6)),
        (rng.uniform(3200.0, 6500.0), rng.uniform(-6.0, 5.0), rng.uniform(0.7, 1.5)),
    ]
    out = signal.astype(np.float64, copy=True)
    for freq_hz, gain_db, q in bands:
        sos = _biquad_peaking_sos(freq_hz, gain_db, q, sample_rate)
        out = sosfilt(sos, out)
    return out.astype(np.float32)


def apply_gain_and_soft_clip(
    signal: np.ndarray,
    rng: np.random.Generator,
    gain_db_range: tuple[float, float] = (-8.0, 4.0),
    clip_prob: float = 0.15,
) -> np.ndarray:
    """Apply random gain jitter and occasional mild tanh soft-clipping."""
    gain = 10.0 ** (rng.uniform(*gain_db_range) / 20.0)
    out = signal.astype(np.float32, copy=True) * gain
    if rng.random() < clip_prob:
        threshold = float(rng.uniform(0.55, 0.90))
        out = threshold * np.tanh(out / threshold)
    return out.astype(np.float32)


def fit_or_crop(
    signal: np.ndarray,
    target_len: int,
    rng: np.random.Generator,
    offset_ratio: float | None = None,
) -> np.ndarray:
    """Crop or place signal into a fixed-length buffer without mutating input."""
    if len(signal) == target_len:
        return signal.astype(np.float32, copy=True)
    if len(signal) > target_len:
        start = int(rng.integers(0, len(signal) - target_len + 1))
        return signal[start : start + target_len].astype(np.float32, copy=True)
    buffer = np.zeros(target_len, dtype=np.float32)
    slack = target_len - len(signal)
    start = round(slack * offset_ratio) if offset_ratio is not None else int(rng.integers(0, slack + 1))
    buffer[start : start + len(signal)] = signal
    return buffer
