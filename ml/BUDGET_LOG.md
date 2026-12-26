# VoiceLock GPU Training Budget Log

> **Hard Budget Cap (Default):** \$50.00 USD total.
> **Final Total Cloud Spend:** **\$47.33 / \$50.00** (**\$2.67 under budget** — ZERO active paid resources).

## Cumulative Spend Summary

| Metric | Value |
| :--- | :---: |
| **Final Total GPU + Storage Spend** | **\$47.33** |
| **Remaining Unused Budget** | **\$2.67** |
| **Active Paid Cloud Resources** | **NONE** (`oubff5tu06hyif` deleted `2026-12-25T20:15Z`, `1z9v3ja9e5fuhf` deleted `2026-12-26T00:38Z`, verified `runpodctl pod list` = `[]`) |

## Session Ledger

| Date (UTC) | Milestone | Resource (GPU / Vol / DC) | Rate (\$/hr) | Duration | Session Cost | Cumulative Spend | Notes / Artifacts |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2026-12-23 | Local Pre-Flight | Local Apple M1 Pro (MPS/CPU) | \$0.00 | — | \$0.00 | \$0.00 | Codebase build, 12/12 tests, +18.13 dB MPS overfit, CoreML export verified |
| 2026-12-23 19:21–20:29Z | M0 (Done) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 1.13 hr | \$1.01 | \$1.01 | GPU WavLM overfit (+17.93 dB), 460h EN + BG + RIR + WHAM + REAL-TSE + 4 benchmarks + baselines |
| 2026-12-23 20:29–02:47Z | M1 (Done) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 6.30 hr | \$5.60 | \$6.61 | Scratch Teacher Stage 1: +9.19 dB mean (+11.4 dB median), pres 78.1% |
| 2026-12-24 02:48–06:06Z | M2 Diag + Pivot | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 3.54 hr | \$3.15 | \$9.76 | Diagnosed SI-SDR collapse, benchmarked SepFormer-WHAMR16k & TIGER-speech 0-shot |
| 2026-12-24 06:06–19:43Z | M2/M3 Teacher | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 13.62 hr | \$12.12 | \$21.88 | VoiceLock-TIGER (+2.56 dB Pos/Neg), fixed persistent_workers dynamic seed, 10.4x torch.compile |
| 2026-12-24 19:43–20:14Z | SOTA Teacher | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 0.58 hr | \$0.52 | \$22.40 | Apache-2.0 MossFormer2+FRCRN+CAM++ Teacher: +13.41 dB Libri2Mix-noisy, +9.42 dB WHAMR!, +4.65 dB Pos/Neg |
| 2026-12-24 20:14–05:00Z | Student KD Exp | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 8.77 hr | \$7.80 | \$30.20 | Single-pass Student KD ablation + BSRNN/TIGER-small benchmarks -> discovered PIT + CAM++ breakthrough |
| 2026-12-25 05:00–11:18Z | PIT-Student 6B | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 6.30 hr | \$5.61 | \$35.81 | 6-block/32-band VoiceLock-PIT-Student (150 ep): +9.56 dB Libri2Mix-noisy, +8.46 dB WHAMR!, +8.01 dB BG |
| 2026-12-25 11:18–20:15Z | PIT-Pro 8B v1 | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 8.66 hr | \$7.71 | \$43.52 | 8-block/41-band VoiceLock-PIT-Pro v1 (`+10.22 dB` Libri2Mix, `+9.31 dB` WHAMR!) + pod deleted |
| 2026-12-25 20:21–00:38Z | **PIT-Pro v2 (Perceptual)** | Pod `1z9v3ja9e5fuhf` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 4.28 hr | \$3.81 | **\$47.33** | **Perceptual PIT v2 (60 ep: power-law STFT + WavLM perceptual + LogRMS + streaming startup aug): `+10.78 dB` Libri2Mix, `+10.22 dB` WHAMR! (beats Teacher!), `+8.28 dB` streaming Libri2Mix, `rms_ratio 0.99`, `Timing F1 0.89–0.92` + pod deleted** |
| 2026-12-26 | Local v2 Export | Local Apple M1 Pro | \$0.00 | — | \$0.00 | **\$47.33** | Exported v2 `voicelock_pit_int8.onnx`, `voicelock_campp_int8.onnx`, `VoiceLockSeparator.mlpackage` + re-bundled `VoiceLock.app` |
