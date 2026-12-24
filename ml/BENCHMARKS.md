# VoiceLock SOTA Benchmarks & Student Parity Report

> All numbers below are measured on strict speaker-disjoint held-out test splits with zero leakage.
> Intelligibility (Whisper WER/TER) is always reported alongside acoustic separation (SI-SDRi, PESQ, ESTOI) and DNSMOS to rule out generative hallucination.

## 1. Main Comparison Table (Populated as Phase 1 Runs Complete)

| Model | Params / Size | Libri2Mix-noisy SI-SDRi (dB) | WHAMR! SI-SDRi (dB) | Noisy Pos/Neg Gain (dB) | REAL-TSE TER (%) | REAL-TSE Timing F1 | REAL-TSE Spk Sim | REAL-TSE DNSMOS | BG-Cocktail SI-SDRi (dB) | BG-Cocktail Whisper WER (%) | BG-Cocktail Top-1 Spk ID (%) | RTF (CPU / ANE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unprocessed Mixture | — | 0.00 (PESQ 1.07, ESTOI 0.367) | 0.00 (PESQ 1.07, ESTOI 0.337) | — | TBD | TBD | TBD | TBD | 0.00 (PESQ 1.13, ESTOI 0.258) | TBD | TBD | — |
| Wiener Spectral Baseline | — | +0.28 (PESQ 1.07, ESTOI 0.374) | +0.31 (PESQ 1.07, ESTOI 0.345) | N/A | TBD | TBD | TBD | TBD | +0.13 (PESQ 1.10, ESTOI 0.263) | TBD | TBD | <0.01 |
| SepFormer-WHAMR16k + CAM++ (0-shot) | 26.0M | +8.06 (med +10.32, PESQ 1.46, ESTOI 0.655) | +1.04 (PESQ 1.23, ESTOI 0.470) | N/A | TBD | 0.865 | 0.561 | TBD | -3.13 (PESQ 1.15, ESTOI 0.258) | TBD | TBD | Offline |
| TIGER-speech + CAM++ (0-shot) | 0.82M | +6.20 (med +7.42, PESQ 1.21, ESTOI 0.492) | +6.36 (med +7.21, PESQ 1.18, ESTOI 0.493) | N/A | TBD | 0.799 | 0.612 | TBD | +3.05 (med +4.57, PESQ 1.16, ESTOI 0.339) | TBD | TBD | ~0.12 |
| DeepFilterNet3 (Baseline) | ~2.3M | TBD | TBD | N/A | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| BSRNN-TSE / LookOnceToHear (Baseline) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **VoiceLock-Teacher (Stage 1)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Offline |
| **VoiceLock-Teacher (Stage 2)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Offline |
| **VoiceLock-Teacher (Stage 3 Final)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | Offline |
| **VoiceLock-Student (FP32 PyTorch)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **VoiceLock-Student (Exported ONNX/CoreML)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 2. Export Numerical Parity (PyTorch FP32 vs. ONNX / CoreML)

*Populated in M4 (`ml/scripts/export_models.py`) on 50 held-out test clips (gate: cosine similarity > 0.995).*

## 3. Listening Demo Samples

*Saved under `ml/benchmarks/samples/` (`before.wav` / `after.wav`) after M3 & M4.*
