use std::f32::consts::PI;

use crate::types::{MODEL_SAMPLE_RATE, TrebleBoost};

/// 2nd-order peaking EQ boosting 2–6 kHz speech clarity for age-related hearing loss.
pub struct TrebleBoostFilter {
    mode: TrebleBoost,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl TrebleBoostFilter {
    pub fn new(mode: TrebleBoost) -> Self {
        let mut f = Self {
            mode: TrebleBoost::Off,
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        f.set_mode(mode);
        f
    }

    pub fn set_mode(&mut self, mode: TrebleBoost) {
        if self.mode == mode && self.b0 != 0.0 {
            return;
        }
        self.mode = mode;
        let gain_db = match mode {
            TrebleBoost::Off => {
                self.b0 = 1.0;
                self.b1 = 0.0;
                self.b2 = 0.0;
                self.a1 = 0.0;
                self.a2 = 0.0;
                return;
            }
            TrebleBoost::Mild => 3.5,
            TrebleBoost::Strong => 7.0,
        };
        let sr = MODEL_SAMPLE_RATE as f32;
        let f0 = 3_500.0_f32;
        let q = 0.9_f32;
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f0 / sr;
        let alpha = w0.sin() / (2.0 * q);
        let cos_w0 = w0.cos();

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;

        self.b0 = b0 / a0;
        self.b1 = b1 / a0;
        self.b2 = b2 / a0;
        self.a1 = a1 / a0;
        self.a2 = a2 / a0;
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        if self.mode == TrebleBoost::Off {
            return;
        }
        for s in samples.iter_mut() {
            let x = *s;
            let y = self.b0 * x + self.z1;
            self.z1 = self.b1 * x - self.a1 * y + self.z2;
            self.z2 = self.b2 * x - self.a2 * y;
            *s = y;
        }
    }
}

/// Mix isolated target speech with natural ambient room floor (default 90% isolated).
pub fn blend_ambient(isolated: &[f32], ambient: &[f32], isolation_strength: f32) -> Vec<f32> {
    let iso_w = isolation_strength.clamp(0.50, 1.0);
    let amb_w = 1.0 - iso_w;
    isolated
        .iter()
        .zip(ambient.iter())
        .map(|(&iso, &amb)| iso_w * iso + amb_w * amb)
        .collect()
}

/// Smooth soft-knee peak limiter preventing sudden clinks/pops from hurting listener ears.
pub struct SoftPeakLimiter {
    threshold: f32,
    ceiling: f32,
    envelope: f32,
}

impl SoftPeakLimiter {
    pub fn new() -> Self {
        Self {
            threshold: 0.65,
            ceiling: 0.94,
            envelope: 0.0,
        }
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        let attack = 0.08_f32;
        let release = 0.002_f32;
        for s in samples.iter_mut() {
            let abs_x = s.abs();
            let coeff = if abs_x > self.envelope { attack } else { release };
            self.envelope += coeff * (abs_x - self.envelope);
            if self.envelope > self.threshold {
                let gain = self.threshold / self.envelope;
                *s *= gain;
            }
            if s.abs() > self.threshold {
                let headroom = self.ceiling - self.threshold;
                let excess = (s.abs() - self.threshold) / headroom.max(1e-4);
                *s = s.signum() * (self.threshold + headroom * excess.tanh());
            }
        }
    }
}

impl Default for SoftPeakLimiter {
    fn default() -> Self {
        Self::new()
    }
}

/// Acoustic feedback howling detector monitoring sustained narrowband tonal spikes.
pub struct FeedbackGuard {
    consecutive_hits: u32,
}

impl FeedbackGuard {
    pub fn new() -> Self {
        Self { consecutive_hits: 0 }
    }

    /// Analyze STFT magnitude spectrum `[2, STFT_BINS, n_frames]` for speaker-to-mic howling.
    pub fn detect(&mut self, spec: &[f32], n_bins: usize, n_frames: usize, headphones: bool) -> bool {
        if headphones || n_frames == 0 || n_bins < 32 {
            self.consecutive_hits = 0;
            return false;
        }
        let mut avg_power = vec![0.0_f32; n_bins];
        for f in 10..(n_bins - 4) {
            let mut sum = 0.0_f32;
            for t in 0..n_frames {
                let re = spec[f * n_frames + t];
                let im = spec[n_bins * n_frames + f * n_frames + t];
                sum += re * re + im * im;
            }
            avg_power[f] = sum / n_frames as f32;
        }
        let max_p = avg_power.iter().copied().fold(0.0_f32, f32::max);
        let mean_p = avg_power.iter().sum::<f32>() / n_bins as f32;
        let is_howl = max_p > 0.05 && mean_p > 1e-8 && (max_p / mean_p) > 45.0;
        if is_howl {
            self.consecutive_hits = self.consecutive_hits.saturating_add(1);
        } else {
            self.consecutive_hits = self.consecutive_hits.saturating_sub(1);
        }
        self.consecutive_hits >= 2
    }
}

impl Default for FeedbackGuard {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limiter_clamps_sudden_loud_transients_safely() {
        let mut limiter = SoftPeakLimiter::new();
        let mut buf = vec![2.5_f32; 512];
        limiter.process_in_place(&mut buf);
        for &s in &buf {
            assert!(s.abs() <= 0.95, "sample exceeded ceiling: {s}");
        }
    }

    #[test]
    fn treble_boost_increases_high_frequency_energy() {
        let mut buf: Vec<f32> = (0..1024)
            .map(|i| 0.2 * (2.0 * PI * 3_500.0 * i as f32 / 16_000.0).sin())
            .collect();
        let before: f32 = buf.iter().map(|x| x * x).sum();
        let mut eq = TrebleBoostFilter::new(TrebleBoost::Strong);
        eq.process_in_place(&mut buf);
        let after: f32 = buf.iter().map(|x| x * x).sum();
        assert!(after > before * 2.0);
    }

    #[test]
    fn ambient_blend_respects_strength() {
        let out = blend_ambient(&[1.0, 1.0], &[0.0, 0.0], 0.90);
        assert!((out[0] - 0.90).abs() < 1e-5);
    }
}
