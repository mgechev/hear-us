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

/// Hearing-assist Speech Automatic Gain Control (AGC / leveler).
/// Holds conversational speech at a steady, clear listening level (~ -15 dBFS) without
/// boosting background room noise during pauses.
pub struct SpeechLeveler {
    target_rms: f32,
    gate_rms: f32,
    min_gain: f32,
    max_gain: f32,
    env_rms: f32,
    current_gain: f32,
}

impl SpeechLeveler {
    pub fn new() -> Self {
        Self {
            target_rms: 0.36, // -8.9 dBFS: loud, full-bodied headphone listening volume under iOS .measurement mode
            gate_rms: 0.005,  // -46 dBFS: below this, hold steady without pumping room hiss
            min_gain: 0.50,   // -6.0 dB max attenuation for very loud close speech
            max_gain: 12.0,   // +21.6 dB max boost for quieter / farther speakers
            env_rms: 0.05,
            current_gain: 3.2,
        }
    }

    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        // Responsive hearing-aid AGC time constants @ 16 kHz: fast enough to keep every word
        // at a consistent volume without sluggish multi-second pumping.
        let env_attack = 1.0 - (-1.0_f32 / (0.015 * MODEL_SAMPLE_RATE as f32)).exp();
        let env_release = 1.0 - (-1.0_f32 / (0.140 * MODEL_SAMPLE_RATE as f32)).exp();
        let gain_attack = 1.0 - (-1.0_f32 / (0.020 * MODEL_SAMPLE_RATE as f32)).exp();
        let gain_release = 1.0 - (-1.0_f32 / (0.160 * MODEL_SAMPLE_RATE as f32)).exp();

        for s in samples.iter_mut() {
            let x = *s;
            let sq = x * x;
            let env_sq = self.env_rms * self.env_rms;
            let env_coeff = if sq > env_sq { env_attack } else { env_release };
            let next_env_sq = env_sq + env_coeff * (sq - env_sq);
            self.env_rms = next_env_sq.max(1e-10).sqrt();

            let desired_gain = if self.env_rms >= self.gate_rms {
                (self.target_rms / self.env_rms).clamp(self.min_gain, self.max_gain)
            } else {
                // During pauses, gently relax toward neutral gain without pumping noise.
                self.current_gain.min(1.6)
            };

            let gain_coeff = if desired_gain < self.current_gain {
                gain_attack
            } else {
                gain_release
            };
            self.current_gain += gain_coeff * (desired_gain - self.current_gain);
            *s = x * self.current_gain;
        }
    }
}

impl Default for SpeechLeveler {
    fn default() -> Self {
        Self::new()
    }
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
            threshold: 0.78,
            ceiling: 0.96,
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
            assert!(s.abs() <= 0.97, "sample exceeded ceiling: {s}");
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

    #[test]
    fn speech_leveler_evens_out_soft_and_loud_speech_without_boosting_silence() {
        let mut agc = SpeechLeveler::new();
        let make_tone = |amp: f32, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| amp * (2.0 * PI * 300.0 * i as f32 / MODEL_SAMPLE_RATE as f32).sin())
                .collect()
        };
        let mut quiet_speech = make_tone(0.04, 16_000);
        let mut loud_speech = make_tone(0.32, 16_000);
        agc.process_in_place(&mut quiet_speech);
        let rms_q = (quiet_speech[8_000..].iter().map(|x| x * x).sum::<f32>() / 8_000.0).sqrt();
        agc.process_in_place(&mut loud_speech);
        let rms_l = (loud_speech[8_000..].iter().map(|x| x * x).sum::<f32>() / 8_000.0).sqrt();
        let ratio_db = 20.0 * (rms_l / rms_q.max(1e-6)).log10().abs();
        assert!(
            ratio_db < 3.5,
            "18 dB input swing should compress to < 3.5 dB output swing, got {ratio_db:.2} dB (rms_q={rms_q:.3}, rms_l={rms_l:.3})"
        );
        assert!(rms_q > 0.10, "quiet speech not lifted enough: {rms_q:.3}");
    }
}
