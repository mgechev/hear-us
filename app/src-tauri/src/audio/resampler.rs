/// Lightweight streaming linear resampler between hardware sample rates (44.1/48 kHz) and 16 kHz.
pub struct StreamingResampler {
    in_rate: u32,
    out_rate: u32,
    phase: f64,
    last_sample: f32,
}

impl StreamingResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate: in_rate.max(1),
            out_rate: out_rate.max(1),
            phase: 0.0,
            last_sample: 0.0,
        }
    }

    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) {
        output.clear();
        if input.is_empty() {
            return;
        }
        if self.in_rate == self.out_rate {
            output.extend_from_slice(input);
            self.last_sample = *input.last().unwrap_or(&0.0);
            return;
        }
        let step = self.in_rate as f64 / self.out_rate as f64;
        let n = input.len() as f64;
        while self.phase < n {
            let idx = self.phase.floor() as isize;
            let frac = (self.phase - idx as f64) as f32;
            let s0 = if idx < 0 { self.last_sample } else { input[idx as usize] };
            let s1 = if (idx + 1) as usize >= input.len() {
                input[input.len() - 1]
            } else {
                input[(idx + 1) as usize]
            };
            output.push(s0 + frac * (s1 - s0));
            self.phase += step;
        }
        self.phase -= n;
        self.last_sample = input[input.len() - 1];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resamples_48k_to_16k_and_back() {
        let mut down = StreamingResampler::new(48_000, 16_000);
        let mut up = StreamingResampler::new(16_000, 48_000);
        let src = vec![0.5_f32; 4_800];
        let mut mid = Vec::new();
        let mut back = Vec::new();
        down.process(&src, &mut mid);
        up.process(&mid, &mut back);
        assert_eq!(mid.len(), 1_600);
        assert!((back.len() as isize - 4_800).abs() <= 2);
        assert!((back[100] - 0.5).abs() < 1e-3);
    }
}
