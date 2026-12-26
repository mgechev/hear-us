use std::f32::consts::PI;
use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::types::{STFT_BINS, STFT_HOP, STFT_N_FFT};

pub const CROSSFADE_SAMPLES: usize = 512; // 32 ms @ 16 kHz

/// PyTorch-compatible STFT/ISTFT (`n_fft=512, hop=128, periodic Hann, center=True`).
pub struct StftProcessor {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    window: Vec<f32>,
}

impl StftProcessor {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(STFT_N_FFT);
        let c2r = planner.plan_fft_inverse(STFT_N_FFT);
        let window = (0..STFT_N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / STFT_N_FFT as f32).cos())
            .collect();
        Self { r2c, c2r, window }
    }

    /// Forward STFT returning flattened `[2, STFT_BINS, n_frames]` (real plane then imag plane).
    pub fn stft(&self, signal: &[f32]) -> (Vec<f32>, usize) {
        let pad = STFT_N_FFT / 2;
        let padded = reflect_pad(signal, pad);
        let n_frames = (padded.len() - STFT_N_FFT) / STFT_HOP + 1;
        let mut out = vec![0.0_f32; 2 * STFT_BINS * n_frames];
        let mut frame = vec![0.0_f32; STFT_N_FFT];
        let mut spectrum = self.r2c.make_output_vec();
        let mut scratch = self.r2c.make_scratch_vec();

        for t in 0..n_frames {
            let start = t * STFT_HOP;
            for i in 0..STFT_N_FFT {
                frame[i] = padded[start + i] * self.window[i];
            }
            let _ = self.r2c.process_with_scratch(&mut frame, &mut spectrum, &mut scratch);
            for f in 0..STFT_BINS {
                out[f * n_frames + t] = spectrum[f].re;
                out[STFT_BINS * n_frames + f * n_frames + t] = spectrum[f].im;
            }
        }
        (out, n_frames)
    }

    /// Inverse STFT from flattened `[2, STFT_BINS, n_frames]` back to `signal_len` samples.
    pub fn istft(&self, spec: &[f32], n_frames: usize, signal_len: usize) -> Vec<f32> {
        let pad = STFT_N_FFT / 2;
        let total = (n_frames - 1) * STFT_HOP + STFT_N_FFT;
        let mut acc = vec![0.0_f32; total];
        let mut norm = vec![0.0_f32; total];
        let mut spectrum = self.c2r.make_input_vec();
        let mut frame = self.c2r.make_output_vec();
        let mut scratch = self.c2r.make_scratch_vec();
        let inv_n = 1.0 / STFT_N_FFT as f32;

        for t in 0..n_frames {
            for f in 0..STFT_BINS {
                let re = spec[f * n_frames + t];
                let im = spec[STFT_BINS * n_frames + f * n_frames + t];
                spectrum[f].re = re;
                spectrum[f].im = if f == 0 || f == STFT_BINS - 1 { 0.0 } else { im };
            }
            let _ = self.c2r.process_with_scratch(&mut spectrum, &mut frame, &mut scratch);
            let start = t * STFT_HOP;
            for i in 0..STFT_N_FFT {
                let w = self.window[i];
                acc[start + i] += frame[i] * inv_n * w;
                norm[start + i] += w * w;
            }
        }
        let end = (pad + signal_len).min(total);
        (pad..end)
            .map(|i| if norm[i] > 1e-8 { acc[i] / norm[i] } else { 0.0 })
            .collect()
    }
}

impl Default for StftProcessor {
    fn default() -> Self {
        Self::new()
    }
}

fn reflect_pad(sig: &[f32], pad: usize) -> Vec<f32> {
    let n = sig.len();
    let mut out = vec![0.0_f32; n + 2 * pad];
    if n == 0 {
        return out;
    }
    for i in 0..pad {
        let idx = (pad - i).min(n - 1);
        out[i] = sig[idx];
    }
    out[pad..pad + n].copy_from_slice(sig);
    for i in 0..pad {
        let idx = n.saturating_sub(2 + i);
        out[pad + n + i] = sig[idx];
    }
    out
}

/// Kaldi-compatible 80-bin Log-Mel Filterbank matching `LogMelFbank` in Python (`CAM++`).
pub struct LogMelFbank {
    r2c: Arc<dyn RealToComplex<f32>>,
    povey_window: Vec<f32>,
    mel_filters: Vec<Vec<(usize, f32)>>,
}

impl LogMelFbank {
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(512);
        let povey_window = (0..400)
            .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f32 / 400.0).cos()).powf(0.85))
            .collect();
        let mel_filters = build_htk_mel_bank(16_000.0, 512, 80, 20.0, 7_600.0);
        Self { r2c, povey_window, mel_filters }
    }

    /// Compute mean-normalized `[n_frames, 80]` features matching WeSpeaker CAM++ input.
    pub fn compute(&self, wav_16k: &[f32]) -> (Vec<f32>, usize) {
        if wav_16k.len() < 400 {
            return (vec![0.0_f32; 80], 1);
        }
        let pre: Vec<f32> = (0..wav_16k.len())
            .map(|i| {
                let x = wav_16k[i] * 32_768.0;
                if i == 0 { x } else { x - 0.97 * (wav_16k[i - 1] * 32_768.0) }
            })
            .collect();
        let n_frames = (pre.len() - 400) / 160 + 1;
        let mut feats = vec![0.0_f32; n_frames * 80];
        let mut frame = vec![0.0_f32; 512];
        let mut spectrum = self.r2c.make_output_vec();
        let mut scratch = self.r2c.make_scratch_vec();

        for t in 0..n_frames {
            frame.fill(0.0);
            let start = t * 160;
            for i in 0..400 {
                frame[56 + i] = pre[start + i] * self.povey_window[i];
            }
            let _ = self.r2c.process_with_scratch(&mut frame, &mut spectrum, &mut scratch);
            for (m, weights) in self.mel_filters.iter().enumerate() {
                let power: f32 = weights
                    .iter()
                    .map(|&(bin, w)| {
                        let c = spectrum[bin];
                        (c.re * c.re + c.im * c.im) * w
                    })
                    .sum();
                feats[t * 80 + m] = power.max(1e-6).ln();
            }
        }
        subtract_channel_means(&mut feats, n_frames, 80);
        (feats, n_frames)
    }
}

impl Default for LogMelFbank {
    fn default() -> Self {
        Self::new()
    }
}

fn subtract_channel_means(feats: &mut [f32], n_frames: usize, n_mels: usize) {
    for m in 0..n_mels {
        let mean: f32 = (0..n_frames).map(|t| feats[t * n_mels + m]).sum::<f32>() / n_frames as f32;
        for t in 0..n_frames {
            feats[t * n_mels + m] -= mean;
        }
    }
}

fn hz_to_htk_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn htk_mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

fn build_htk_mel_bank(
    sr: f32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Vec<Vec<(usize, f32)>> {
    let n_bins = n_fft / 2 + 1;
    let m_min = hz_to_htk_mel(f_min);
    let m_max = hz_to_htk_mel(f_max);
    let hz_pts: Vec<f32> = (0..=n_mels + 1)
        .map(|i| htk_mel_to_hz(m_min + (m_max - m_min) * i as f32 / (n_mels + 1) as f32))
        .collect();
    let freqs: Vec<f32> = (0..n_bins).map(|b| b as f32 * sr / n_fft as f32).collect();

    (0..n_mels)
        .map(|m| {
            let (left, center, right) = (hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]);
            let mut weights = Vec::new();
            for (b, &f) in freqs.iter().enumerate() {
                let up = (f - left) / (center - left).max(1e-6);
                let down = (right - f) / (right - center).max(1e-6);
                let w = up.min(down).max(0.0);
                if w > 0.0 {
                    weights.push((b, w));
                }
            }
            weights
        })
        .collect()
}

/// Align current `[stem0, stem1]` permutation to previous overlap with inertia.
/// Note: VoiceLock-PIT-Pro predicts phase-coherent complex STFT masks, so we only resolve
/// stem permutation (0 <-> 1) and preserve complex phase unless a genuine polarity flip
/// (`corr < -0.75`) occurs — preventing destructive `stem0 - stem1` cancellation.
pub fn align_stems_with_inertia(
    prev_overlap: &[Vec<f32>; 2],
    curr_stems: &mut [Vec<f32>; 2],
    overlap_len: usize,
    inertia_bonus: f32,
) -> bool {
    if prev_overlap[0].len() < overlap_len || curr_stems[0].len() < overlap_len {
        return false;
    }
    let c00 = signed_norm_corr(&prev_overlap[0][..overlap_len], &curr_stems[0][..overlap_len]);
    let c11 = signed_norm_corr(&prev_overlap[1][..overlap_len], &curr_stems[1][..overlap_len]);
    let c01 = signed_norm_corr(&prev_overlap[0][..overlap_len], &curr_stems[1][..overlap_len]);
    let c10 = signed_norm_corr(&prev_overlap[1][..overlap_len], &curr_stems[0][..overlap_len]);

    let keep_score = c00.abs() + c11.abs() + inertia_bonus;
    let swap_score = c01.abs() + c10.abs();
    let swapped = swap_score > keep_score;

    if swapped {
        curr_stems.swap(0, 1);
        if c01 < -0.75 {
            negate_slice(&mut curr_stems[0]);
        }
        if c10 < -0.75 {
            negate_slice(&mut curr_stems[1]);
        }
    } else {
        if c00 < -0.75 {
            negate_slice(&mut curr_stems[0]);
        }
        if c11 < -0.75 {
            negate_slice(&mut curr_stems[1]);
        }
    }
    swapped
}

pub fn signed_norm_corr(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut ea = 0.0_f32;
    let mut eb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        ea += x * x;
        eb += y * y;
    }
    let denom = (ea * eb).sqrt();
    if denom < 1e-8 { 0.0 } else { dot / denom }
}

pub fn negate_slice(buf: &mut [f32]) {
    for x in buf.iter_mut() {
        *x = -*x;
    }
}

/// Apply raised-cosine COLA crossfade at the start of `next_hop` using `prev_tail`.
pub fn apply_cola_crossfade(prev_tail: &[f32], next_hop: &mut [f32]) {
    let n = prev_tail.len().min(next_hop.len()).min(CROSSFADE_SAMPLES);
    for i in 0..n {
        let fade_in = 0.5 - 0.5 * (PI * i as f32 / n as f32).cos();
        let fade_out = 1.0 - fade_in;
        next_hop[i] = prev_tail[i] * fade_out + next_hop[i] * fade_in;
    }
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&x| x * x).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

pub fn l2_normalize(vec: &mut [f32]) {
    let norm = vec.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-8 { 0.0 } else { dot / denom }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stft_istft_reconstructs_signal_accurately() {
        let proc = StftProcessor::new();
        let n = 4096;
        let sig: Vec<f32> = (0..n)
            .map(|i| 0.4 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let (spec, frames) = proc.stft(&sig);
        let rec = proc.istft(&spec, frames, n);
        assert_eq!(rec.len(), n);
        let err: f32 = sig.iter().zip(rec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err < 1e-3, "max STFT/ISTFT reconstruction error too high: {err}");
    }

    #[test]
    fn align_stems_fixes_swap_and_sign_inversion() {
        let s0: Vec<f32> = (0..512).map(|i| (i as f32 * 0.1).sin()).collect();
        let s1: Vec<f32> = (0..512).map(|i| (i as f32 * 0.27).cos()).collect();
        let prev = [s0.clone(), s1.clone()];
        let mut curr = [s1.iter().map(|x| -x).collect(), s0.clone()];
        let swapped = align_stems_with_inertia(&prev, &mut curr, 512, 0.06);
        assert!(swapped);
        assert!(cosine_similarity(&prev[0], &curr[0]) > 0.999);
        assert!(cosine_similarity(&prev[1], &curr[1]) > 0.999);
    }

    #[test]
    fn log_mel_fbank_produces_zero_mean_80_bins() {
        let fbank = LogMelFbank::new();
        let sig: Vec<f32> = (0..16_000).map(|i| 0.1 * (2.0 * PI * 300.0 * i as f32 / 16_000.0).sin()).collect();
        let (feats, frames) = fbank.compute(&sig);
        assert_eq!(frames, 98);
        assert_eq!(feats.len(), frames * 80);
        let mean_bin0: f32 = (0..frames).map(|t| feats[t * 80]).sum::<f32>() / frames as f32;
        assert!(mean_bin0.abs() < 1e-4);
    }
}
