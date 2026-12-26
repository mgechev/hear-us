# VoiceLock SOTA Benchmarks & Student Parity Report

> All numbers below are measured on strict speaker-disjoint held-out test splits with zero leakage (`ml/benchmarks/evals/*.json`).
> Intelligibility (Whisper WER/TER), absolute output SI-SDR, amplitude fidelity (`rms_ratio`), and high-frequency preservation (`>3.4 kHz`) are reported alongside relative SI-SDRi to rule out amplitude collapse or generative hallucination.

## 1. Main Comparison Table (Zero-Leakage Held-Out Test Sets)

| Model | Size / Params | Libri2Mix-noisy SI-SDRi (dB) | WHAMR! SI-SDRi (dB) | Noisy Pos/Neg Gain (dB) | Timing F1 | Spk Sim | RMS Ratio | BG-Cocktail SI-SDRi (dB) | Realistic EN Abs SI-SDR / PESQ / ESTOI / WER | Realistic BG Abs SI-SDR / PESQ / ESTOI | CoreML ANE RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unprocessed Mixture | — | 0.00 (PESQ 1.07, ESTOI 0.367) | 0.00 (PESQ 1.07, ESTOI 0.337) | — | — | — | — | 0.00 (PESQ 1.13, ESTOI 0.258) | -0.20 dB | -0.41 dB | — |
| Wiener Spectral Baseline | — | +0.28 (PESQ 1.07, ESTOI 0.374) | +0.31 (PESQ 1.07, ESTOI 0.345) | N/A | — | — | — | +0.13 | — | — | <0.01 |
| SepFormer-WHAMR16k + CAM++ (0-shot) | 26.0M | +8.06 (med +10.32, PESQ 1.46, ESTOI 0.655) | +1.04 (PESQ 1.23, ESTOI 0.470) | N/A | 0.865 | 0.561 | — | -3.13 | — | — | Offline |
| TIGER-speech + CAM++ (0-shot) | 0.82M | +6.20 (med +7.42, PESQ 1.21, ESTOI 0.492) | +6.36 (med +7.21, PESQ 1.18, ESTOI 0.493) | N/A | 0.799 | 0.612 | — | +3.05 | — | — | 0.598 |
| **VoiceLock Composite Teacher (Apache-2.0)** | MossFormer2 + FRCRN + CAM++ (~200 MB) | **+13.41** (med +15.17, PESQ 1.84, ESTOI 0.736) | +9.42 (med +10.99, PESQ 1.54, ESTOI 0.558) | **+4.65** (-0.57 → +4.08) | 0.899 | 0.648 | — | +5.73 (med +6.65) | — | — | Offline |
| VoiceLock-PIT-Student (6B / 32-band) | 4.46M (`14.4 MB` INT8) | +9.56 (med +10.24, PESQ 1.47, ESTOI 0.560) | +8.46 (med +8.78, PESQ 1.40, ESTOI 0.465) | +3.74 | 0.831 | 0.585 | — | +8.01 | — | — | ~0.16 |
| VoiceLock-PIT-Pro v1 (8B / 41-band, SI-SDR only) | 5.99M (`16.66 MB` INT8) | +10.22 (med +11.03, PESQ 1.47, ESTOI 0.574) | +9.31 (med +9.73, PESQ 1.41, ESTOI 0.486) | +4.80 | 0.442 | 0.600 | 0.34 (collapsed) | +8.25 | — | — | 0.244 |
| **VoiceLock-PIT-Pro v2 — Perceptual Offline (Shipping)** | **5.99M (`16.66 MB` INT8 / `22.89 MB` CoreML incl. CAM++)** | **+10.78** (med **+11.80**, PESQ **1.63**, ESTOI **0.616**, WER **31.6%**) | **+10.22** (med **+10.39**, PESQ **1.49**, ESTOI **0.552**) — **Beats 200 MB Teacher!** | **+3.39** (+2.39 → +5.78, med +9.29) | **0.886–0.924** | **0.637–0.673** | **0.98–1.00** | +5.87 (med +7.09, 31.6 dB absent supp) | **+8.85 dB** (med +8.84) / **1.72** / **0.669** / **38.7%** | **+6.76 dB** (med **+7.58**) / **1.53** / **0.615** | **0.284** (`91 ms` / `320 ms`) |
| **VoiceLock-PIT-Pro v2 — Live Streaming (320 ms hop)** | **Same shipping checkpoint (direct-window CAM++ + sign-lock)** | **+8.28** (med **+9.91**, PESQ **1.51**, ESTOI **0.619**, WER **42.5%**) | **+5.96** (med **+7.50**, PESQ **1.37**, ESTOI **0.520**) | **+4.20** (-0.98 → +3.22, med +6.67) | **0.867–0.891** | **0.641–0.644** | **0.98–1.02** | +0.32 (med +2.82, 6.9 dB absent supp) | **+3.63 dB** (med **+6.63**) / **1.54** / **0.621** / **46.6%** | **+4.25 dB** (med **+5.85**) / **1.49** / **0.613** | **0.284** (`91 ms` / `320 ms`) |

### Key v1 → v2 Real-World Listening Improvements
- **Eliminated amplitude collapse:** `rms_ratio` fixed from `0.06–0.34` (v1) to **`0.98–1.00`** across all EN and BG benchmarks (`Timing F1` doubled `0.44 → 0.89–0.92`).
- **Preserved >3.4 kHz consonant clarity:** High-frequency energy ratio `0.92–0.997` via power-law `p=0.3` complex STFT + 2× `≥2 kHz` weighting + frozen `WavLM-Base+` perceptual loss.
- **Turned around live streaming by `+12.7 dB` (EN) / `+17.6 dB` (BG):** Replaced chained rolling-buffer alignment with direct-window `CAM++` scoring + gated overlap continuity + phase sign-lock (`Libri2Mix` streaming `-4.46 → +8.28 dB`, `Realistic BG` streaming `-12.88 → +4.76 dB` SI-SDRi).
- **Beat the 200 MB offline Teacher on WHAMR!:** `+10.22 dB` vs `+9.42 dB` (`+0.80 dB`) with a `16.66 MB` on-device model.

## 2. Export Numerical Parity & On-Device Budget Verification (`ml/exports/export_pit_report.json`)

Measured on Apple M1 Pro over **50 held-out random spectral chunks** (`1.60s` sliding window, `320 ms` hop, `320 ms` lookahead):

| Artifact | Format | Size (MB) | Mean Cosine vs PyTorch FP32 | Min Cosine vs PyTorch FP32 | Median Latency / 320 ms Hop | RTF | Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `voicelock_pit_fp32.onnx` | ONNX FP32 | 25.16 | `1.000000` | `1.000000` | 303.0 ms (CPU) | 0.947 | PASS parity |
| `voicelock_pit_int8.onnx` | ONNX INT8 | 8.28 | `0.995941` | `0.987796` | 300.8 ms (CPU) | 0.940 | PASS (`>0.995`) |
| `voicelock_campp_int8.onnx` | ONNX INT8 | 8.38 | — | — | ~12 ms (enrollment) | — | PASS |
| **`VoiceLockSeparator.mlpackage`** | **CoreML FP16 (GPU/ANE)** | **14.51** | **`0.999999`** | **`0.999997`** | **90.99 ms** | **0.284** | **PASS (`<0.35` RTF & `<35 MB`)** |
| **Total On-Device Bundle (ONNX INT8 / CoreML FP16 + CAM++)** | — | **16.66 / 22.89 MB** | **`> 0.9959`** | — | **90.99 ms** | **0.284** | **ALL GATES PASSED** |

## 3. Listening Demo Samples

Saved under `ml/benchmarks/samples/`:
- **v2 Offline (`pit_pro_v2_offline/samples/`):** `realistic_en_test_00{0,1,2}_{before,after,target}.wav`, `libri2mix_noisy_test_00{0,1,2}_*.wav`, `whamr_test_00{0,1,2}_*.wav`
- **v2 Streaming (`pit_pro_v2_streaming/samples/`):** `realistic_en_test_00{0,1,2}_{before,after,target}.wav`, `libri2mix_noisy_test_00{0,1,2}_*.wav`, `whamr_test_00{0,1,2}_*.wav`
- **v1 & Teacher baselines:** `ml/benchmarks/samples/{pit_pro,composite_teacher}/samples/`
