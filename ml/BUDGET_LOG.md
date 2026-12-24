# VoiceLock GPU Training Budget Log

> **Hard Budget Cap (Default):** \$50.00 USD total (expandable only with empirical evidence + explicit user approval).
>
> **Target Envelope:**
> - **M0** (Data prep + baseline eval): <= \$2.00
> - **M1** (Teacher Stage 1 — Clean high-overlap curriculum): <= \$10.00
> - **M2** (Teacher Stage 2 — Noisy + reverb + Pos/Neg + Multi-target + Presence): <= \$18.00
> - **M3** (Teacher Stage 3 — REAL-TSE adaptation + optional 1-step CFM ablation): <= \$5.00
> - **M4** (Student Distillation + ONNX/CoreML Export): <= \$12.00
> - **Buffer** (Emergency ablation / rerun): <= \$3.00

## Cumulative Spend Summary

| Metric | Value |
| :--- | :---: |
| **Total GPU + Storage Spend to Date** | **\$22.40** |
| **Remaining Default Budget** | **\$27.60** |
| **Active Paid Cloud Resources** | Pod `oubff5tu06hyif` (`NVIDIA GeForce RTX 4090`, `EUR-IS-2`, \$0.89/hr + 120GB vol) — started `2026-12-23T19:21:33Z` |

## Session Ledger

| Date (UTC) | Milestone | Resource (GPU / Vol / DC) | Rate (\$/hr) | Duration | Session Cost | Cumulative Spend | Notes / Artifacts |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2026-12-23 | Local Pre-Flight | Local Apple M1 Pro (MPS/CPU) | \$0.00 | — | \$0.00 | \$0.00 | Codebase build, 12/12 tests, +18.13 dB MPS overfit, CoreML RTF 0.129 |
| 2026-12-23 19:21–20:29Z | M0 (Done) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 1.13 hr | \$1.01 | \$1.01 | GPU WavLM overfit (+17.93 dB), 460h EN + BG + RIR + WHAM + REAL-TSE + 4 benchmarks + baselines |
| 2026-12-23 20:29–02:47Z | M1 (Done) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 6.30 hr | \$5.60 | \$6.61 | Scratch Teacher Stage 1: +9.19 dB mean (+11.4 dB median), pres 78.1% |
| 2026-12-24 02:48–06:06Z | M2 Diag + Pivot | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 3.54 hr | \$3.15 | \$9.76 | Diagnosed SI-SDR collapse, benchmarked SepFormer-WHAMR16k & TIGER-speech 0-shot, pivoted to warm-started VoiceLock-TIGER |
| 2026-12-24 06:06–19:43Z | M2/M3 Teacher (Done) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 13.62 hr | \$12.12 | \$21.88 | VoiceLock-TIGER (+2.56 dB Pos/Neg gain) + fixed persistent_workers dynamic seed + 10.4x torch.compile |
| 2026-12-24 19:43–20:14Z | SOTA Composite Teacher (Done) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 0.58 hr | \$0.52 | \$22.40 | Apache-2.0 MossFormer2+FRCRN+CAM++ Teacher: +13.41 dB Libri2Mix-noisy, +9.42 dB WHAMR!, +4.65 dB Pos/Neg, +5.73 dB BG |
| 2026-12-24 20:14Z– | M4 Student KD (Active) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | In progress | — | — | 2,000-clip Composite Teacher KD cache + 55-epoch VoiceLockStudent distillation (max 240m ≈ \$3.60) |
