# VoiceLock — End-to-End ML & Application Specification

> **Purpose:** Self-contained engineering specification for an autonomous coding agent (Gemini Neon) to research, train, benchmark, distill, and ship **VoiceLock** — a state-of-the-art voice isolation and live speaker-recognition hearing-aid application for Desktop and Mobile (iOS/Android).

---

## 1. Executive Summary & Hard Constraints

VoiceLock turns a laptop or smartphone (paired with AirPods or any wired/Bluetooth headphones) into a smart personal hearing aid that:

1. **Isolates human voices at SOTA quality** in noisy, reverberant, multi-speaker environments (restaurants, family dinners, crowded rooms).
2. **Learns and recognizes familiar people's voices** locally on-device, automatically labeling recognized humans while they speak — even during overlapping speech.
3. **Separates multiple active speakers simultaneously**, letting the listener choose to hear **one specific person**, **multiple selected people at once** (e.g., everyone at their table), or **all voices denoised**, while muting everyone else (and optionally muting the listener's own voice).

### Non-Negotiable Constraints

| Constraint | Requirement |
| :--- | :--- |
| **Execution Order** | **Phase 1 (ML Training & SOTA Verification) MUST succeed and pass all quantitative gates before Phase 2 (App Build).** |
| **GPU Training Budget** | **Initial budget: \$50 USD total** on rented NVIDIA GPU compute (target split: **~\$35 SOTA Teacher**, **~\$12–\$15 Distilled Student**, **~\$2–\$3 buffer/prep**). **Expandable only with explicit user approval** if the agent presents convincing empirical proof that additional compute will yield meaningful gains plus a concrete dollar estimate. |
| **Model Strategy** | **Teacher → Student Knowledge Distillation.** Beat/challenge public SOTA with a full-capacity Teacher, then distill into a compact, 100%-offline on-device Student (<25–35 MB quantized) for Desktop + iPhone/Android. |
| **Languages** | **English + Bulgarian** prioritized, plus multilingual speaker diversity (VoxCeleb2 / Common Voice / FLEURS / VoxPopuli). Must pass both standard English SOTA benchmarks and a held-out Bulgarian cocktail-party benchmark. |
| **Latency vs. Quality** | **Voice isolation quality > ultra-low latency.** Target **near-real-time chunked streaming (~250–500 ms lookahead)** so the model has sufficient acoustic context for superior separation and works cleanly over Bluetooth (AirPods) and wired headphones alike. |
| **App Stack** | **Tauri v2** (Rust backend + native mobile audio plugins) + **Solid 2.0 + TypeScript** frontend, targeting **Desktop (macOS/Windows/Linux)** and **Mobile (iOS + Android)**. |
| **Audio Hardware** | Must work seamlessly with **iPhone + AirPods** as well as **any wired or Bluetooth headphones**. |
| **Privacy** | **100% local/offline inference and storage.** Zero cloud audio streaming, zero external API calls at runtime. |

---

## 2. System Architecture Overview

```mermaid
flowchart LR
    subgraph Phase1["Phase 1: NVIDIA GPU Training ($50 Initial Budget)"]
        D["3-Stage Curriculum Data (EN + BG + Multi)"] --> T["VoiceLock-Teacher (WavLM-Large + TF-Locoformer/SPMamba)"]
        T --> B["SOTA Benchmarks (Libri2Mix, WHAMR!, REAL-TSE, BG-Cocktail)"]
        T --> KD["Knowledge Distillation (Waveform + T-F + Presence Logits)"]
        KD --> S["VoiceLock-Student (<30 MB ONNX + CoreML)"]
    end

    subgraph Phase2["Phase 2: Tauri v2 + Solid 2.0 App (100% Offline)"]
        Mic["Device Mic (iPhone Built-in / Desktop)"] --> Ring["Chunked Ring Buffer (250-500 ms lookahead)"]
        Ring --> Engine["Rust/Swift Inference Engine (Student + Speaker Encoder)"]
        VB["Local Voicebook (Saved Embeddings + Frame Banks)"] <--> Engine
        Engine --> UI["Solid 2.0 UI (Screen 1: Voices / Screen 2: Active Listen)"]
        Engine --> Out["Headphones / AirPods (A2DP / Wired)"]
    end

    S --> Engine
```

---

## 3. Phase 1 — SOTA Machine Learning System (\$50 GPU Budget)

### 3.1 Budget Governance & Anti-Waste Protocol

> [!CAUTION]
> **Initial \$50 GPU Budget (Expandable Only With Evidence + Approval).** The agent MUST track cumulative GPU spend in `ml/BUDGET_LOG.md` after every training session, stay strictly within \$50 by default, and NEVER leave a cloud GPU pod running idle during coding, debugging, or data exploration.

#### Recommended Compute Strategy
* **Primary GPU:** 1× **NVIDIA RTX 4090 (24 GB VRAM)** (~\$0.40–\$0.60/hr → **~80–110 GPU hours** for \$50) or 1× **A100/L40S** selectively if larger batch size speeds up Teacher convergence at lower dollar-per-epoch cost.
* **Mandatory Pre-Flight Sanity Check (Before Every Paid Run):**
  1. Verify data pipeline, loss, shapes, and gradients on CPU/local MPS first.
  2. Run a **2-minute overfit test on 16 mixtures** on GPU — confirm loss drops near zero and SI-SDRi rises >15 dB before launching multi-hour training.
* **Strict Budget Envelope:**

| Milestone | Task | Budget Cap | Stop / Go Criterion |
| :--- | :--- | :---: | :--- |
| **M0** | Dataset download, preprocessing, split creation, baseline eval (CPU / cheap pod) | \$2 | Zero speaker overlap verified across all splits; baseline scores logged |
| **M1** | **Teacher Stage 1:** Clean high-overlap curriculum pretraining (EN + BG + VoxCeleb2) | \$10 | Clean 2-spk SI-SDRi > 20 dB on Libri2Mix-clean & BG-clean |
| **M2** | **Teacher Stage 2:** Noisy + reverberant + Pos/Neg enrollments + multi-target + Presence Head | \$18 | Beat baselines on Libri2Mix-noisy, WHAMR!, Noisy Pos/Neg TSE, and BG-Cocktail |
| **M3** | **Teacher Stage 3:** REAL-TSE sim-to-real adaptation + optional 1-step Flow Refiner ablation | \$5 | Verified SOTA / best-in-class metrics across benchmarks; Teacher frozen |
| **M4** | **Student Distillation + Export:** Distill Teacher → Compact Student, INT8/FP16 ONNX + CoreML | \$12 | Student retains ≥90% Teacher SI-SDRi gain & RTF < 0.35 on mobile/desktop |
| **Buffer** | Emergency ablation / rerun reserve | \$3 | Only used if an ablation shows >0.5 dB recoverable gain |

#### Budget Extension Protocol (Requesting > \$50)
The user is open to increasing the GPU training budget beyond \$50 **only if the agent makes a convincing, evidence-backed case first**. Before exceeding \$50, the agent MUST pause and present a short **Budget Extension Proposal** containing:
1. **Current Standing:** Exact scores achieved so far vs. SOTA targets across benchmarks (`Libri2Mix-noisy`, `WHAMR!`, `REAL-TSE`, `bg_cocktail_test`) and total USD spent to date.
2. **Empirical Proof of Headroom:** Concrete validation learning curves, error breakdown, or small-scale ablation results showing that the model is genuinely still improving (e.g., validation SI-SDRi / WER still trending steadily upward, or a validated architectural/data ablation already proven on a short run). No hand-waving or speculative scaling requests.
3. **Concrete Dollar Estimate:** Exact GPU type, hourly rate, estimated extra hours, **exact dollar increase requested** (e.g., `+$30` or `+$50`), and the projected metric gain & stop-loss condition if gains flatten early.
4. **Wait for Explicit Approval:** Do not spin up additional paid compute beyond \$50 until the user approves the extension.

---

### 3.2 Datasets & 3-Stage Curriculum (English + Bulgarian + Multilingual)

Do **not** use paid LDC datasets (such as WSJ0). Use strictly open / freely accessible corpora with **guaranteed speaker-disjoint train/val/test partitions**:

#### Core Corpora
1. **English Speech:**
   * **LibriSpeech** (`train-clean-100`, `train-clean-360`, `train-other-500`, `dev-clean`, `test-clean`)
   * **Libri2Mix** (official benchmark mixtures: `mix_clean` and `mix_both` at 16 kHz)
   * **WHAM! / WHAMR!** (real ambient noise + room impulse responses + reverberant benchmark mixtures)
2. **Bulgarian Speech:**
   * **Mozilla Common Voice — Bulgarian (`bg`)** (`mozilla-foundation/common_voice`)
   * **Google FLEURS — Bulgarian (`bg_bg`)** (`google/fleurs`)
   * **Meta VoxPopuli — Bulgarian (`bg`)** (`facebook/voxpopuli`)
   * *Action:* Construct a deterministic, speaker-disjoint **`bg_cocktail_test`** benchmark (200 mixtures: 2–3 overlapping Bulgarian speakers + WHAM/DNS café/street noise + real RIRs, with both clean and noisy enrollments, plus 15% target-absent clips to test false-positive silence suppression). Save its manifest in `ml/benchmarks/bg_cocktail_test.json`.
3. **Multilingual & Real-World Conversational Generalization:**
   * **VoxCeleb2** (or DNS Challenge clean multilingual speech) for massive speaker/timbre diversity and realistic mic coloration.
   * **DNS Challenge Noises + OpenSLR-28 Room Impulse Responses (RIRs)** for dynamic on-the-fly augmentation.
   * **REAL-TSE / REAL-T** (`REAL-TSE/REAL-T`, IEEE SLT 2026) for real-world far-field conversational benchmarking and Stage-3 curriculum adaptation.

#### 3-Stage Training Curriculum (Inspired by MERL's REAL-TSE Winning Strategy)
* **Stage 1 — Clean High-Overlap Foundation (~25% of Teacher budget):**
  * Dynamic on-the-fly mixtures with explicit language balancing (**~60% English, ~30% Bulgarian via upsampling across Common Voice + FLEURS + VoxPopuli, ~10% other multilingual / bilingual EN+BG mixtures**) of 2–3 clean speakers, high overlap (60–100%).
  * Teaches crisp harmonic disentanglement and speaker-prompt binding rapidly across both English and Bulgarian phonetics without noisy gradients.
* **Stage 2 — Real-World Chaos, Turn-Taking & Multi-Prompt Conditioning (~55% of Teacher budget):**
  * Dynamic 2–4 speaker mixtures (maintaining **~30% Bulgarian** and bilingual EN+BG overlap so Bulgarian is a first-class citizen, not a minority tail) with realistic conversational pauses/turn-taking, WHAM/DNS noise (SNR −5 dB to +15 dB), OpenSLR-28/WHAMR! RIRs, random mic EQ coloration, and clipping/gain jitter.
  * **Target Count Sampling:** Sample `k ∈ {0, 1, 2, 3}` positive targets per mixture:
    * `k = 0` (15% of batches): target speaker is **absent** → ground truth is silence (teaches Presence Head & eliminates target-absent leakage!).
    * `k = 1` (55%): single target speaker isolation (aligns directly with standard TSE benchmarks).
    * `k = 2..3` (30%): **multi-target isolation** (target waveform = sum of selected speakers; teaches the model to cleanly isolate a whole dinner table!).
  * **Noisy Positive + Negative Enrollment Sampling:** 50% clean enrollment, 50% noisy/overlapping enrollment paired with a **Negative Prompt** (segment containing interferers/background without the target, or an explicitly excluded speaker such as the listener's own voice).
* **Stage 3 — Sim-to-Real Polish & Optional 1-Step Flow Refiner (~20% of Teacher budget):**
  * Short fine-tune on REAL-TSE far-field conversational mixtures (using curriculum pseudo-targets / real-recording augmentation).
  * Run a disciplined ablation (capped at \$3–\$4) testing a lightweight **1-step Conditional Flow-Matching (CFM) spectral refiner** anchored on Stage-1 output to restore crisp high-frequency consonants (`s/f/t/k`) — **keep it only if** it improves DNSMOS/PESQ *without* degrading ASR WER/TER or SI-SDR.

---

### 3.3 Teacher Architecture (`VoiceLock-Teacher`)

Design for maximum voice-isolation accuracy within 24–80 GB VRAM (`bf16` mixed precision + gradient checkpointing):

1. **Front-End Representation (16 kHz):**
   * Complex STFT (`n_fft=512`, `hop_length=128`, `win_length=512`, Hann window → 257 frequency bins, 8 ms frame hop).
   * **Pretrained Speech Foundation Guidance:** **WavLM-Large** (`microsoft/wavlm-large`, pretrained on 94k hours of overlapping-speech denoising).
     * Keep WavLM frozen in Stage 1 (or cache features / apply rank-8 LoRA to top 6 layers in Stage 2) to save VRAM and GPU hours.
     * Compute a learned weighted sum of WavLM hidden layers, upsample/align to the STFT frame rate, and project via a linear + LayerNorm adapter into the T-F feature stream.
2. **Speaker Encoder & Prompt Bank:**
   * Use a pretrained open-source SOTA speaker encoder (**WeSpeaker ResNet293 / CAM++** via `wespeaker` or **WavLM-SV**) to extract both:
     * Global L2-normalized speaker identity vector `e ∈ R^256` (for fast Voicebook cosine matching), and
     * Compact frame-level acoustic prompt tokens `F ∈ R^(T_p × D)` (downsampled to ~16–32 representative frames via attentive pooling or k-means/top-k clean frames).
3. **Multi-Prompt Conditioning (Positive `{P}` + Negative `{N}`):**
   * At each T-F backbone block, inject speaker conditioning via:
     * **Cross-Attention to Positive Prompt Bank `{P_1, ..., P_k}`** (concatenated frame tokens across all selected target speakers, with learned `+1` role embedding), and
     * **Cross-Attention / Gated Suppression from Negative Prompt Bank `{N_1, ..., N_m}`** (with learned `-1` role embedding; supports own-voice mute and NeurIPS-style noisy positive/negative enrollment contrast).
     * **FiLM Modulation** (`gamma, beta`) from aggregated positive/negative speaker embeddings for fast global spectral conditioning.
4. **Core Time-Frequency Backbone:**
   * **TF-Locoformer** (6 blocks) or **SPMamba** (Bidirectional Mamba T-F blocks — linear temporal complexity and much lower VRAM than vanilla TF-GridNet).
   * Alternates **Frequency-axis modeling** (capturing harmonic stacks `F0, 2×F0, ...` across all 257 bins) and **Time-axis modeling** (tracking speaker continuity across overlaps and pauses).
5. **Dual Output Heads (Single Forward Pass):**
   * **Head 1 — Isolation Head:** Predicts complex spectral mapping `(Real, Imag)` → ISTFT → isolated waveform `y_hat` for the selected target set `{P} \ {N}`, plus an auxiliary **Residual Speech Head** predicting remaining non-target human speech (used for discovering unfamiliar voices in Screen 2!).
   * **Head 2 — Speaker Presence / Recognition Head:** Lightweight multi-head cross-attention pooling over shared encoder features against any candidate Voicebook embedding `e_i`, outputting calibrated chunk-level speech presence probability `p_i ∈ [0, 1]`. Enables simultaneous detection of all familiar contacts in the room at <1% extra compute.
6. **Composite Loss Function:**
   * **Target-Present (`k ≥ 1`):** Scale-Invariant SDR (`SI-SDR`) + Multi-Resolution Complex STFT magnitude/phase loss + WavLM perceptual feature loss + Speaker Identity Cosine Preservation loss (`1 - cos(SpkEnc(y_hat), SpkEnc(y))`).
   * **Target-Absent (`k = 0`):** Energy-suppression loss (`10 * log10(||y_hat||^2 + eps)` vs. mixture energy) so absent speakers produce clean silence instead of leaked interferers.
   * **Presence Head:** Binary Cross-Entropy (BCE) with focal weighting over all active/inactive contacts in the batch.

---

### 3.4 Student Architecture (`VoiceLock-Student`) & Knowledge Distillation

The Student is the model that ships inside the Tauri v2 desktop and mobile app. It must run **100% offline** with **250–500 ms chunked lookahead** and zero WavLM dependency at inference time.

1. **Architecture:**
   * Lightweight **Band-Split / Interleaved T-F Backbone** (inspired by **TIGER** or **Compact Causal+Lookahead TF-Locoformer / Streaming Mamba-TF**): **~4M–10M parameters**, targeting **<25–35 MB** after FP16/INT8 export.
   * **Streaming Window Geometry:**
     * Processing window: `1.5–2.0 s` causal ring buffer + **`250–500 ms` lookahead** (e.g., 320 ms chunk hop / 320 ms lookahead), stitched with overlap-add (Hann/COLA) for click-free continuous audio.
   * **Includes BOTH Output Heads:** Isolation Head (`{P}`, `{N}`) + Speaker Presence Head + Residual Speech Slot (for discovering unknown voices).
   * **Compact On-Device Speaker Encoder:** Export **CAM++ / WeSpeaker-Lite** (~7M params, ~8–14 MB quantized ONNX/CoreML) alongside the Student for Voicebook enrollment and unknown-voice clustering.
2. **Distillation Protocol (M4, ~\$12 budget):**
   * Generate/stream rich soft targets from the frozen **VoiceLock-Teacher** on 50k–100k noisy + reverberant English & Bulgarian mixtures (including `k = 0, 1, 2, 3` targets and noisy positive/negative enrollments).
   * **Distillation Losses:**
     * Teacher-waveform SI-SDR + Multi-Res Complex STFT matching (`alpha = 0.5` ground-truth + `0.5` Teacher soft target),
     * Intermediate T-F hidden representation MSE (via linear projection adapter from Student → Teacher dims),
     * KL-divergence / BCE matching on Teacher Presence Head logits.
3. **Export & Parity Verification:**
   * Export Student + Speaker Encoder to:
     * **ONNX** (FP32 + FP16 + INT8 dynamic/static quantized) for Desktop (Rust `ort`) and Android.
     * **CoreML `.mlpackage`** (FP16 / W8A16 via `coremltools`) targeting Apple Neural Engine (ANE) for iOS & macOS.
   * **Parity Check:** Verify cosine similarity > 0.995 between PyTorch FP32 and exported ONNX/CoreML outputs on 50 held-out test clips.

---

### 3.5 Phase 1 Benchmarks & Quantitative Exit Gates

Phase 1 is **not complete** until the agent logs a complete, zero-leakage evaluation table in `ml/BENCHMARKS.md` comparing open baselines (**DeepFilterNet3**, **LookOnceToHear / Waveformer**, **BSRNN-TSE / TF-GridNet baseline**) against `VoiceLock-Teacher` and `VoiceLock-Student`:

| Benchmark | Primary Metrics | Teacher Target (SOTA Goal) | Student Gate (Ship Criterion) |
| :--- | :--- | :--- | :--- |
| **Libri2Mix-noisy (TSE)** | SI-SDRi, PESQ, ESTOI | **≥ 16.5 dB SI-SDRi** (beat baseline TF-GridNet/USEF-TSE) | ≥ 90% of Teacher SI-SDRi gain |
| **WHAMR! (Noisy + Reverb TSE)** | SI-SDRi, PESQ, ESTOI | Beat published single-channel TSE baseline by ≥ 0.5–1.0 dB | ≥ 90% of Teacher SI-SDRi gain |
| **Noisy Pos/Neg Enrollment TSE** | SI-SDRi gain vs. Pos-only | **≥ +1.5 to +2.0 dB** over positive-only noisy enrollment | Preserves positive/negative gain |
| **REAL-TSE (SLT 2026)** | Whisper TER, Timing F1, Spk Sim, DNSMOS | Beat official BSRNN baselines across all 4 metrics; competitive with top challenge entries | Minimal TER degradation (<2% abs vs. Teacher) |
| **Bulgarian Cocktail (`bg_cocktail_test`)** | SI-SDRi, Whisper-BG WER, Top-1 Spk ID | High SI-SDRi + **≥ 90% Top-1 familiar-voice ID** in 2–3 speaker overlap | ≥ 88% Top-1 familiar-voice ID |
| **On-Device Speed & Size** | Model size, RTF, RAM | N/A (offline/GPU Teacher) | **< 35 MB total**, **RTF < 0.35** on Apple Silicon & iPhone 14+ (ANE/CPU) |

---

## 4. Phase 2 — End-to-End Tauri v2 + Solid 2.0 Application

### 4.1 Technology Stack & Exact Setup Rules

* **App Framework:** **Tauri v2** (`@tauri-apps/cli@^2`, `@tauri-apps/api@^2`) targeting Desktop (`macos`, `windows`, `linux`) and Mobile (`ios`, `android`).
* **Frontend:** **Solid 2.0 + TypeScript** (strict mode):
  * Requirements: **Node.js `>= 22.12.0`**, **Vite 8 or 9**.
  * Packages: `solid-js`, `@solidjs/web`, devDependency `@solidjs/vite-plugin` *(do NOT use legacy `vite-plugin-solid`)*.
  * `tsconfig.json`: `"jsx": "preserve"`, `"jsxImportSource": "@solidjs/web"`, `"strict": true`.
  * Entry: `render(() => <App />, document.getElementById('app')!)` imported from `@solidjs/web`.
* **Audio & ML Runtime Architecture:**
  * **Desktop (Rust core in `src-tauri`):**
    * Audio I/O: `cpal` with lock-free SPSC ring buffers (`ringbuf`) separating real-time audio callbacks (zero heap allocations, zero locks!) from the inference worker thread.
    * DSP: `realfft` / `rustfft` for STFT/ISTFT + Hann overlap-add + lightweight resampling (`rubato`) between hardware sample rate (48/44.1 kHz) and model rate (16 kHz).
    * Inference: `ort` (ONNX Runtime Rust crate) with CoreML EP (macOS), DirectML/CUDA (Windows/Linux), and optimized CPU fallback.
  * **iOS (Custom Tauri v2 Swift Mobile Plugin — `tauri-plugin-voicelock-audio`):**
    * Uses `AVAudioEngine` + `AVAudioSession` in Swift for rock-solid low-overhead PCM capture/playback and CoreML (`.mlpackage`) / ORT-CoreML execution on the **Apple Neural Engine (ANE)**.
    * **CRITICAL AirPods / Bluetooth Audio Routing Rule:**
      * Standard Bluetooth HFP (Hands-Free Profile) forces AirPods into awful **8–16 kHz mono SCO audio** for both mic and speaker, which destroys voice isolation quality.
      * **Default `AVAudioSession` configuration:**
        * Category: `.playAndRecord`
        * Mode: `.measurement` (disables iOS's aggressive built-in AGC/voice processing that fights our neural model!)
        * Options: `[.allowBluetoothA2DP, .defaultToSpeaker]` *(intentionally omitting `.allowBluetooth` HFP by default!)*
        * **Default Route:** Capture crisp 48 kHz audio from the **iPhone's built-in microphone** (placed on the table or held) → run Student on ANE → play crystal-clear stereo/mono isolated speech out over **A2DP to AirPods or any Bluetooth/wired headphones**!
      * Provide a single Settings toggle (`"Use Bluetooth Headset Mic (Lower Quality)"`) only if a user explicitly wants AirPods mic input (which switches to `.allowBluetooth`).
      * Handle `AVAudioSession.routeChangeNotification` (plugging/unplugging wired headphones, putting AirPods in/out), phone-call interruptions, and enable `UIBackgroundModes: ["audio"]` so Active Listening continues smoothly when the iPhone screen locks on a dinner table.
      * Declare `NSMicrophoneUsageDescription` and `NSBluetoothAlwaysUsageDescription` in `Info.plist`.
  * **Android (Custom Tauri v2 Kotlin/Rust Plugin):**
    * `AudioRecord` / `Oboe` with `VOICE_RECOGNITION` / `UNPROCESSED` input source (device mic) → Bluetooth A2DP / wired headphone output + Foreground Service for screen-off listening + ONNX Runtime Android (NNAPI / XNNPACK CPU).

---

### 4.2 Local Voicebook & Live Multi-Speaker Discovery Engine

#### Local Data Schema (100% Offline, Stored in `app_data_dir()/voicebook/`)
```json
{
  "id": "uuid-v4",
  "name": "Mom",
  "is_self": false,
  "avatar_color": "#4F46E5",
  "created_at": "2026-12-23T12:00:00Z",
  "updated_at": "2026-12-23T12:00:00Z",
  "enrolled_speech_sec": 14.2,
  "quality_score": 0.92,
  "embedding_path": "embeddings/<id>.f32",
  "prompt_bank_path": "prompts/<id>.f32",
  "enrollment_audio_path": "clips/<id>.wav"
}
```
* Keeping the short cleaned `enrollment_audio_path` locally allows **zero-re-recording upgrades** if the Student model is updated later, and lets users play back a 2-second snippet to verify which voice belongs to which entry.

#### How Active Listening + Recognition + Multi-Speaker Extraction Works in Real Time
Every chunk (`~250–320 ms` hop, `1.5–2.0 s` sliding context, `250–500 ms` lookahead):

1. **Familiar Voice Detection (Known Contacts):**
   * Run the Student's shared T-F encoder once on the incoming audio window.
   * Run the lightweight **Presence Head** against **all saved Voicebook contacts** (supports 50+ contacts in <1 ms).
   * Apply temporal hysteresis (EMA smoothing + 2-chunk onset / 4-chunk release debounce) so contact badges don't flicker mid-word.
2. **Unfamiliar Voice Discovery ("Who Else Is Talking?"):**
   * Extract the **Residual Speech** stream (human speech not explained by active known contacts).
   * If residual speech VAD > threshold, run the lightweight **2-slot blind residual separator + Speaker Encoder (CAM++)** to compute clean embeddings for unfamiliar voices.
   * Cluster embeddings online via cosine similarity (`threshold ≈ 0.62`, smoothed over 3–10 s, `EvoTSE`-style running prototype update) and assign **unique, stable session names** (e.g., **`Guest 1`**, **`Guest 2`**, **`Guest 3`**) that stay persistently bound to each person's voiceprint for the entire session (never randomly swapping labels when someone pauses and speaks again!).
   * Keep every heard `Guest N` visible on Screen 2 (with a subtle `"Clear Heard Guests"` reset option) so users can toggle them back on even after they pause, and provide a one-tap **`Save`** action on any `Guest N` card to give them a permanent name in the Voicebook immediately.
3. **Selective Voice Isolation (Output to Headphones):**
   * Based on the user's current selection on Screen 2:
     * **Selected contacts/voices** → Positive Prompt Bank `{P_1, ..., P_k}` (supports 1 *or* multiple voices simultaneously!).
     * **Unselected active voices** (plus any contact marked `is_self` when `"Mute My Voice"` is enabled) → Negative Prompt Bank `{N_1, ..., N_m}`.
     * **No specific speaker selected ("All Voices" mode)** → keep all human speech while suppressing non-speech background noise.
   * Output isolated waveform through an optional **Ambient Blend slider** (default 90–95% isolated + 5–10% soft natural room floor so it doesn't feel unnaturally dead) and **soft peak limiter** (prevents sudden loud clinks/pops from hurting the listener's ears!).

---

### 4.3 UI / UX Specification (Two Screens — Accessible & Effortless)

> [!IMPORTANT]
> **Design for real-world usability by an older adult at a noisy restaurant:**
> * Large touch targets (`>= 48×48 px`), clean typography, high contrast (WCAG AA+), dark-mode-first palette (comfortable in dim restaurants), zero jargon.
> * **Default Landing Screen is Screen 2 (`Listen`)** — opening the app starts actively listening immediately (after one-time mic permission).

#### Navigation
* Clean 2-tab bar (bottom bar on mobile, compact header/rail on desktop):
  1. **`Listen`** *(Default — Screen 2)*
  2. **`Voices`** *(Screen 1)*

---

#### Screen 2 — `Listen` (Default Screen: Active Listening & Live Voice Selection)
* **Top Status Bar:**
  * Big **Active Listening indicator** + one-tap **Pause / Resume** toggle.
  * **Audio Route Pill** showing active input & output (e.g., `iPhone Mic → AirPods Pro`), with a clear warning banner if no headphones are connected (to prevent speaker-to-mic acoustic feedback howling!).
* **Main Area — Voices in the Room (Persistent Familiar Voices + Heard Guests):**
  * **Always shows ALL saved Familiar Voices from the Voicebook** — even if they have **not spoken yet** or are currently quiet — so the listener can pre-select who they want to hear before a conversation starts (e.g., tap **`Mom`** right when sitting down at a restaurant, and stay locked onto her across pauses).
  * **Automatically appends every unfamiliar human heard in the session** with a **unique, persistent session name** (**`Guest 1`**, **`Guest 2`**, **`Guest 3`**, etc.) and distinct color badge.
  * **Clean Ordering & Visual States:**
    * Sort or group cleanly: **Currently Speaking / Selected** voices highlighted prominently (pulsing live speech ring + `"Speaking"` badge), **Recently Heard / Quiet** familiar & guest voices right below (`"Quiet"`), and **Not Yet Heard** familiar voices clearly visible (`"Listening for…"` — still one-tap selectable!).
    * **Recognized Familiar Voice Card:** Saved name (e.g., **`Mom`**), colored avatar ring, live state (`Speaking` / `Quiet` / `Listening for…`), and bold **Selected (Listening)** state.
    * **Heard Unfamiliar Voice Card:** Unique session name (**`Guest 1`**, **`Guest 2`**), pulsing speech ring, selectable just like familiar voices, plus a compact **`Save`** button to name and promote them into the permanent Voicebook.
  * **Selection Semantics (Toggle & Combine Freely):**
    * Tapping any card (familiar or `Guest N`, whether currently speaking or quiet) toggles them **ON/OFF** — supporting **single-voice focus** *and* **arbitrary multi-voice combinations** (e.g., `Mom + Minko + Guest 1` active simultaneously while muting everyone else and background noise).
    * Quick-action pill row above the cards: **`All Voices`** (clear selection → denoise all humans), **`Mute My Voice`** toggle (if a `My Voice` profile exists), and a subtle **`Clear Guests`** reset button when switching rooms.
* **Compact Bottom Control Strip (Collapsible):**
  * **Isolation Strength** slider (`Natural 50%` ↔ `Max Focus 100%`, default `90%`).
  * **Clarity / Treble Boost** toggle (`Off / Mild / Strong` — gentle high-frequency shelf boost around 2–6 kHz helpful for age-related hearing loss).
  * **Gear icon** (minimal modal): toggle Bluetooth headset mic override, view active model info & latency readout.

---

#### Screen 1 — `Voices` (Teach, Review, Renew & Delete Voices)
* **Primary CTA:** Large **`+ Teach a New Voice`** button at top.
* **Saved People List:**
  * Each saved profile card displays:
    * Name, color avatar, optional **`My Voice`** badge, enrolled speech duration & quality indicator (e.g., `Strong • 15s`), and a small **Play 2s Preview** button.
    * Actions:
      * **`Renew / Improve`** — opens the live listener pre-attached to this person, letting you either **Add more samples** (merges into their prompt bank for better accuracy!) or **Re-record from scratch**.
      * **`Rename`** (inline edit) & **`Mark as My Voice`** toggle.
      * **`Delete`** (with clean confirmation dialog).
* **Teach / Renew Voice Flow (Modal or Sub-View within Screen 1):**
  1. Immediately activates microphone and shows a **live voice-activity waveform** + circular **progress ring** tracking clean active speech seconds (minimum **4 s**, recommended **10–15 s**).
  2. Live helper feedback: `"Listening… keep talking naturally"` / `"Noisy room detected — hold phone a bit closer"` (still allows enrollment using noisy-enrollment extraction!).
  3. **Name input field** (e.g., `"Dad"`, `"Mom"`) + optional checkbox `"This is my own voice (enables Mute My Voice)"`.
  4. **`Save Voice`** button → computes embedding + denoised prompt bank locally in <1 s → returns to the saved list (and immediately activates recognition on Screen 2!).

---

### 4.4 Future Iteration Extension Hook — Live Per-Speaker Transcription (EN + BG)

*Out of scope for v1 implementation, but design the audio/inference pipeline cleanly now so v2 requires zero refactoring:*

* **Why our architecture unlocks SOTA live captions for free:** Standard on-device transcription fails in noisy multi-speaker rooms. Because VoiceLock's audio engine already produces **clean, noise-free, speaker-attributed 16 kHz PCM chunks** tagged with `(speaker_id, speaker_label, is_active, timestamp_ms)`, adding live subtitles later is a clean plug-in.
* **Required v1 Architectural Seam (Minimal Boilerplate):**
  * Define a non-blocking Rust/Swift trait/protocol `IsolatedAudioSink` (default no-op in v1) that receives the clean isolated 16 kHz PCM buffer alongside active speaker metadata `(selected_speaker_ids, active_speaker_labels, timestamp_ms)`.
  * In v2, an on-device multilingual ASR backend—such as **`whisper.cpp` (`whisper-large-v3-turbo` quantized)** for EN+BG or **`BuzzASR`** for specialized Bulgarian—can subscribe directly to `IsolatedAudioSink` and emit speaker-attributed live captions (e.g., `Mom: "Can you pass the water?"`, `Guest 1: "..."`) straight to Screen 2.

---

## 5. Repository Structure

Create a clean, self-contained monorepo (do **not** place inside an unrelated workspace):

```text
voicelock/
├── README.md                     # Architecture overview, benchmark results, build/run guide
├── ml/
│   ├── BUDGET_LOG.md             # Running ledger of GPU hours & exact USD spend (<= $50)
│   ├── BENCHMARKS.md             # Full apples-to-apples SOTA & Student parity tables
│   ├── pyproject.toml            # Python 3.11+, PyTorch, torchaudio, datasets, onnx, coremltools
│   ├── scripts/
│   │   ├── prepare_datasets.py   # Download & build speaker-disjoint EN + BG + RIR manifests
│   │   ├── build_bg_benchmark.py # Deterministic bg_cocktail_test generator
│   │   ├── eval_baselines.py     # Evaluate DeepFilterNet3, LookOnceToHear, BSRNN baselines
│   │   ├── train_teacher.py      # 3-stage curriculum training (bf16, checkpointing, W&B/CSV logs)
│   │   ├── distill_student.py    # Teacher -> Student distillation
│   │   ├── evaluate_sota.py      # Libri2Mix-noisy, WHAMR!, Pos/Neg, REAL-TSE, BG-Cocktail eval
│   │   └── export_models.py      # Export ONNX (FP32/FP16/INT8) + CoreML (.mlpackage) + parity test
│   └── voicelock_ml/
│       ├── data/                 # Dynamic mixer, RIR conv, Pos/Neg enrollment sampler, multi-target
│       ├── models/               # teacher.py, student.py, wavlm_adapter.py, tf_backbone.py, heads.py
│       ├── losses/               # sisdr.py, mr_stft.py, silence_loss.py, distillation.py
│       └── streaming/            # Ring-buffer chunked overlap-add & online speaker tracker prototype
└── app/
    ├── package.json              # Solid 2.0 (solid-js, @solidjs/web, @solidjs/vite-plugin, Vite 8/9)
    ├── tsconfig.json             # jsx: preserve, jsxImportSource: @solidjs/web
    ├── vite.config.ts
    ├── index.html
    ├── src/
    │   ├── index.tsx
    │   ├── App.tsx               # 2-tab shell (defaulting to ListenScreen)
    │   ├── screens/
    │   │   ├── ListenScreen.tsx  # Screen 2: Active listening, live voice orbs, multi-select, Save
    │   │   └── VoicesScreen.tsx  # Screen 1: Voicebook list, teach/renew/delete flow
    │   ├── components/           # VoiceCard, WaveformMeter, AudioRoutePill, EnrollModal
    │   ├── state/                # Solid 2.0 signals/stores + Tauri IPC bindings
    │   └── styles/               # High-contrast, accessible, mobile-first dark UI
    └── src-tauri/
        ├── Cargo.toml            # tauri v2, cpal, ort, realfft, ringbuf, rubato, serde, rusqlite
        ├── tauri.conf.json       # Desktop + iOS/Android bundle & model resource config
        ├── capabilities/         # Tauri v2 permissions
        ├── src/
        │   ├── main.rs / lib.rs  # Tauri commands & event streaming to Solid 2.0 UI
        │   ├── audio/            # Lock-free ring buffer, STFT/ISTFT, COLA, feedback guard, limiter
        │   ├── ml/               # ORT/CoreML session runner, Presence scorer, online clusterer
        │   └── storage/          # Local Voicebook persistence (JSON + .f32 tensors + .wav clips)
        └── plugins/
            └── voicelock-audio/  # Custom Tauri v2 Swift (iOS AVAudioSession/CoreML) & Kotlin (Android) plugins
```

---

## 6. Phased Execution Plan & Verification Checklist

The executing Neon agent MUST follow these phases sequentially and verify every gate before moving on:

### Phase 1A — Data, Baselines & Sanity Verification (Budget ≤ \$2)
- [ ] Set up `ml/` environment and download open EN + BG + noise + RIR + REAL-TSE datasets.
- [ ] Enforce and unit-test **zero speaker leakage** across train/val/test splits (both EN and BG).
- [ ] Generate deterministic `bg_cocktail_test` (200 mixtures).
- [ ] Evaluate at least 2 open baselines (e.g., `DeepFilterNet3` + `BSRNN-TSE` / `LookOnceToHear`) on the exact evaluation scripts to establish honest starting numbers.
- [ ] Pass the **16-sample overfit sanity check** for `VoiceLock-Teacher`.

### Phase 1B — Teacher Training & SOTA Verification (Budget ≤ \$33)
- [ ] Run **Stage 1** (clean overlap pretrain) → log metrics & GPU spend.
- [ ] Run **Stage 2** (noisy + reverb + Pos/Neg + `k ∈ {0..3}` multi-target + Presence Head) → log metrics & GPU spend.
- [ ] Run **Stage 3** (REAL-TSE adaptation + optional 1-step CFM refiner ablation — keep only if strictly net-positive on intelligibility + quality).
- [ ] Produce final `ml/BENCHMARKS.md` table across Libri2Mix-noisy, WHAMR!, Noisy Pos/Neg TSE, REAL-TSE, and `bg_cocktail_test`, plus saved listening demo samples (`before.wav` / `after.wav`).

### Phase 1C — Student Distillation, Export & Mobile Readiness (Budget ≤ \$12)
- [ ] Distill `VoiceLock-Teacher` → `VoiceLock-Student` (<35 MB total including Speaker Encoder).
- [ ] Export ONNX (desktop/Android) and CoreML `.mlpackage` (iOS) and verify numerical parity (`cosine > 0.995`).
- [ ] Verify Student meets ≥90% Teacher SI-SDRi retention, ≥88% BG Top-1 recognition, and **RTF < 0.35** on desktop CPU/MPS (and projected/tested iOS ANE).
- [ ] Verify chunked streaming (250–500 ms lookahead overlap-add) produces **zero boundary clicks/pops** and smooth online speaker tracking.

### Phase 2A — Tauri v2 + Rust Core + Solid 2.0 Desktop App
- [ ] Scaffold Tauri v2 + **Solid 2.0** (`@solidjs/vite-plugin`, `@solidjs/web`, strict TS).
- [ ] Implement Rust lock-free audio capture/playback (`cpal` + `ringbuf`), STFT/ISTFT, `ort` inference, online unknown-voice clustering, and local Voicebook storage.
- [ ] Build **Screen 1 (`Voices`)** — teach new voice, list all people, renew/improve voice, rename, mark as "My Voice", delete.
- [ ] Build **Screen 2 (`Listen` — default screen)** — starts listening immediately on open, **always displays all saved familiar voices** (whether speaking, quiet, or not yet heard), assigns **unique persistent session names** (`Guest 1`, `Guest 2`, …) to unfamiliar heard voices, supports toggling or combining any subset of familiar and guest voices (plus `All Voices`, `Mute My Voice`, and `Clear Guests`), and allows saving guests inline.
- [ ] Expose the lightweight no-op `IsolatedAudioSink` trait/callback hook in the audio engine so a future iteration can plug in live EN+BG per-speaker transcription (`whisper.cpp` / `BuzzASR`) with zero pipeline rewrite.
- [ ] Include **Feedback Protection** (detect speaker-to-mic loop / warn when no headphones are attached) and soft output limiter.
- [ ] Write unit tests for Rust DSP/ring-buffer/Voicebook and end-to-end integration test feeding a multi-speaker WAV mixture through the engine and verifying speaker recognition + isolation output.

### Phase 2B — Mobile (iOS + Android) Integration & AirPods Verification
- [ ] Initialize Tauri v2 iOS & Android targets (`tauri ios init`, `tauri android init`).
- [ ] Implement Swift `voicelock-audio` plugin with `AVAudioSession` (`.playAndRecord`, `.measurement`, `[.allowBluetoothA2DP, .defaultToSpeaker]`, iPhone mic → AirPods/headphones output, route-change handling, `UIBackgroundModes: audio`) and CoreML ANE inference.
- [ ] Implement Android audio plugin (device mic → A2DP/wired output + foreground service + ONNX Runtime Android).
- [ ] Verify build cleanliness (`cargo check`, `cargo test`, `npm run build`, `tauri build`, and `tauri ios build` / Xcode project verification).
- [ ] Document physical-device QA checklist for the user to run on **iPhone + AirPods** and **wired headphones** (since iOS Simulator cannot test AirPods Bluetooth routing or Apple Neural Engine speed).

---

## 7. Operational Rules for the Executing Neon Agent

1. **Confirm Before Spending Paid GPU Dollars (and Before Exceeding \$50):** Before launching any paid cloud GPU pod, present the exact GPU choice, hourly rate, estimated run duration, and projected cumulative spend against the \$50 initial budget. If more compute is genuinely warranted, pause and submit the evidence-backed **Budget Extension Proposal** (Section 3.1) with a concrete dollar estimate and wait for user approval.
2. **Never Hardcode Secrets or Paths:** Read RunPod/HuggingFace tokens exclusively from environment variables.
3. **No Silent Metric Hacking:** Evaluate all benchmarks on strict speaker-disjoint held-out test sets; never tune thresholds on test splits; always report intelligibility (Whisper WER/TER) alongside SI-SDR and DNSMOS to rule out generative hallucination.
4. **Pause cleanly for Device-Only Steps:** When iOS code signing / Apple Developer provisioning or live physical iPhone + AirPods testing is required, leave the Xcode project cleanly configured and provide exact 3-step run instructions for the user.
