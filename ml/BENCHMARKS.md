# VoiceLock SOTA Benchmarks & Student Parity Report

> All numbers below are measured on strict speaker-disjoint held-out test splits with zero leakage (`ml/benchmarks/evals/*.json`).
> Intelligibility (Whisper WER/TER) is always reported alongside acoustic separation (SI-SDRi, PESQ, ESTOI) to rule out generative hallucination.

## 1. Main Comparison Table (Zero-Leakage Held-Out Test Sets)

| Model | Size / Params | Libri2Mix-noisy SI-SDRi (dB) | WHAMR! SI-SDRi (dB) | Noisy Pos/Neg Gain (dB) | REAL-TSE TER (%) | Timing F1 | Spk Sim | BG-Cocktail SI-SDRi (dB) | BG Whisper WER (%) | BG Absent Supp (dB) | CoreML ANE RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unprocessed Mixture | — | 0.00 (PESQ 1.07, ESTOI 0.367) | 0.00 (PESQ 1.07, ESTOI 0.337) | — | — | — | — | 0.00 (PESQ 1.13, ESTOI 0.258) | — | 0.0 | — |
| Wiener Spectral Baseline | — | +0.28 (PESQ 1.07, ESTOI 0.374) | +0.31 (PESQ 1.07, ESTOI 0.345) | N/A | — | — | — | +0.13 (PESQ 1.10, ESTOI 0.263) | — | — | <0.01 |
| SepFormer-WHAMR16k + CAM++ (0-shot) | 26.0M | +8.06 (med +10.32, PESQ 1.46, ESTOI 0.655) | +1.04 (PESQ 1.23, ESTOI 0.470) | N/A | — | 0.865 | 0.561 | -3.13 (PESQ 1.15, ESTOI 0.258) | — | — | Offline |
| TIGER-speech + CAM++ (0-shot) | 0.82M | +6.20 (med +7.42, PESQ 1.21, ESTOI 0.492) | +6.36 (med +7.21, PESQ 1.18, ESTOI 0.493) | N/A | — | 0.799 | 0.612 | +3.05 (med +4.57, PESQ 1.16, ESTOI 0.339) | — | — | 0.598 |
| **VoiceLock Composite Teacher (Apache-2.0)** | MossFormer2 + FRCRN + CAM++ (~200 MB) | **+13.41** (med +15.17, PESQ 1.84, ESTOI 0.736) | **+9.42** (med +10.99, PESQ 1.54, ESTOI 0.558) | **+4.65** (-0.57 → +4.08) | 87.56 | 0.899 | 0.648 | +5.73 (med +6.65) | 107.06 | 40.1 | Offline |
| **VoiceLock-PIT-Student (6B / 32-band)** | 4.46M (`14.4 MB` INT8 incl. CAM++) | +9.56 (med +10.24, PESQ 1.47, ESTOI 0.560) | +8.46 (med +8.78, PESQ 1.40, ESTOI 0.465) | +3.74 (+2.09 → +5.84) | 78.23 | 0.831 | 0.585 | +8.01 (med +8.05) | 105.44 | 48.4 | ~0.16 |
| **VoiceLock-PIT-Pro (8B / 41-band, Shipping On-Device Model)** | **5.99M (`16.66 MB` INT8 / `22.89 MB` CoreML incl. CAM++)** | **+10.22** (med **+11.03**, PESQ 1.47, ESTOI 0.574) | **+9.31** (med **+9.73**, PESQ 1.41, ESTOI 0.486) — **98.8% of Teacher!** | **+4.80** (+1.26 → +6.06, med +9.34) | **69.96** (stream) / 79.88 (off) | 0.442 | **0.600** | **+8.25** (med **+8.30**) | **100.33** | **48.7** | **0.244** (`78 ms` / `320 ms`) |

## 2. Export Numerical Parity & On-Device Budget Verification (`ml/exports/export_pit_report.json`)

Measured on Apple M1 Pro over **50 held-out random spectral chunks** (`1.60s` sliding window, `320 ms` hop, `320 ms` lookahead):

| Artifact | Format | Size (MB) | Mean Cosine vs PyTorch FP32 | Min Cosine vs PyTorch FP32 | Median Latency / 320 ms Hop | RTF | Gate Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `voicelock_pit_fp32.onnx` | ONNX FP32 | 25.16 | `1.000000` | `1.000000` | 295.3 ms (CPU) | 0.923 | PASS parity |
| `voicelock_pit_int8.onnx` | ONNX INT8 | 8.28 | `0.999531` | `0.999384` | 293.5 ms (CPU) | 0.917 | PASS (`>0.995`) |
| `voicelock_campp_int8.onnx` | ONNX INT8 | 8.38 | — | — | ~12 ms (enrollment) | — | PASS |
| **`VoiceLockSeparator.mlpackage`** | **CoreML FP16 (GPU/ANE)** | **14.51** | **`1.000000`** | **`1.000000`** | **78.01 ms** | **0.244** | **PASS (`<0.35` RTF & `<35 MB`)** |
| **Total On-Device Bundle (ONNX INT8 / CoreML FP16 + CAM++)** | — | **16.66 / 22.89 MB** | **`> 0.9995`** | **`> 0.9993`** | **78.01 ms** | **0.244** | **ALL GATES PASSED** |

## 3. Listening Demo Samples

Saved under `ml/benchmarks/samples/`:
- `ml/benchmarks/samples/pit_pro/samples/libri2mix_noisy_test_00{0,1,2}_{before,after}.wav`
- `ml/benchmarks/samples/pit_pro/samples/whamr_test_00{0,1,2}_{before,after}.wav`
- `ml/benchmarks/samples/composite_teacher/samples/libri2mix_noisy_test_00{0,1,2}_{before,after}.wav`
- `ml/benchmarks/samples/composite_teacher/samples/whamr_test_00{0,1,2}_{before,after}.wav`
