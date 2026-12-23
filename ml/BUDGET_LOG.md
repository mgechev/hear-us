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
| **Total GPU + Storage Spend to Date** | **\$1.01** |
| **Remaining Default Budget** | **\$48.99** |
| **Active Paid Cloud Resources** | Pod `oubff5tu06hyif` (`NVIDIA GeForce RTX 4090`, `EUR-IS-2`, \$0.89/hr + 120GB vol) — started `2026-12-23T19:21:33Z` |

## Session Ledger

| Date (UTC) | Milestone | Resource (GPU / Vol / DC) | Rate (\$/hr) | Duration | Session Cost | Cumulative Spend | Notes / Artifacts |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 2026-12-23 | Local Pre-Flight | Local Apple M1 Pro (MPS/CPU) | \$0.00 | — | \$0.00 | \$0.00 | Codebase build, 10/10 tests, +18.13 dB MPS overfit, CoreML RTF 0.129 |
| 2026-12-23 19:21–20:29Z | M0 (Done) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | 1.13 hr | \$1.01 | \$1.01 | GPU WavLM overfit (+17.93 dB), 460h EN + BG + RIR + WHAM + REAL-TSE + 4 benchmarks (zero leakage) |
| 2026-12-23 20:26Z– | M1 (Active) | Pod `oubff5tu06hyif` RTX 4090 24GB (`EUR-IS-2`) | \$0.89 | In progress | — | — | Teacher Stage 1 (clean high-overlap EN+BG, WavLM-Large frozen, max 360 min) |
