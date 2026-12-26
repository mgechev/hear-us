# VoiceLock (`hear-us`)

**Real-time, 100% on-device voice isolation and live speaker recognition for people with hearing disabilities — supporting English and Bulgarian.**

VoiceLock separates overlapping speech and removes background restaurant noise & reverberation directly on your Mac, iPhone, or Android device so you can tap one or multiple people (`Mom`, `Dad`, `Guest 1`, …) and hear only them clearly through AirPods or wired headphones.

---

## Architecture Overview

```text
Mic (48 kHz built-in mic; iOS .measurement + A2DP avoids 8 kHz HFP SCO!)
  │
  ▼  Lock-free SPSC ringbuf (zero alloc/locks in audio callback)
Resampler (48/44.1 kHz → 16 kHz) ──► 1.60 s sliding context / 320 ms hop
  │
  ▼  STFT (n_fft=512, hop=128, Hann) → [1, 2, 257, 201]
VoiceLock-PIT-Pro Separator (8-block / 41-band TF-Locoformer, 5.99M params)
  │  Desktop/Android: ONNX INT8 (8.28 MB)  |  iOS ANE: CoreML FP16 (14.51 MB, RTF 0.244)
  ▼  ISTFT + Signed Overlap Inertia Alignment + 32 ms COLA Crossfade
[Clean Stem 0, Clean Stem 1]
  │
  ├──► Rolling 3.0 s per-stem buffer → Kaldi 80-bin LogMel → WeSpeaker CAM++ INT8 (8.38 MB)
  │      └──► Online Familiar-Voice EMA + Hysteresis Tracker (Voicebook)
  │           & Online Unfamiliar Guest Clustering ("Guest 1", "Guest 2", …)
  │
  ├──► Multi-Select Positive − Negative Stem Router
  │      • Arbitrary subset selection (1, 2, 3+ voices)
  │      • "All Voices" mode (denoise all humans)
  │      • "Mute My Voice" self-voice suppression
  │      • Absent-target silence suppression
  │
  ├──► IsolatedAudioSink (v2 zero-refactor seam for whisper.cpp / BuzzASR EN+BG captions)
  │
  ▼
Ambient Blend (default 90% isolated / 10% natural floor)
  → Clarity / Treble Boost Biquad EQ (2–6 kHz: Off / Mild / Strong)
  → Acoustic Feedback Howling Guard + Soft Peak Limiter
  → Resampler (16 kHz → 48 kHz) → AirPods (A2DP) / Wired Headphones
```

---

## Repository Structure

```text
hear-us/
├── README.md
├── spec.md                         # Full ML & application specification
├── ml/                             # Phase 1: Data, training, benchmarks, export
│   ├── BENCHMARKS.md               # Zero-leakage evaluation tables (EN + BG + REAL-TSE)
│   ├── BUDGET_LOG.md               # Cloud GPU spend ledger ($47.33 / $50.00)
│   ├── voicelock_ml/               # Models, losses, datasets, streaming tracker
│   ├── scripts/                    # Dataset builders, training, evaluation, ONNX/CoreML export
│   ├── benchmarks/                 # Saved JSON metrics & listening samples
│   └── exports/                    # Exported ONNX INT8 + CoreML .mlpackage + parity report
└── app/                            # Phase 2: Tauri v2 + Solid 2.0 cross-platform app
    ├── package.json                # Solid 2.0 (@solidjs/web, @solidjs/vite-plugin, Vite 8)
    ├── src/                        # Accessible dark-mode-first UI (Listen + Voices screens)
    └── src-tauri/
        ├── src/                    # Rust core: cpal/ringbuf I/O, STFT/LogMel, ort, Voicebook, tracker, sink
        ├── tests/onnx_e2e.rs       # Real ONNX end-to-end streaming integration test
        ├── resources/models/       # Bundled INT8 ONNX models (16.66 MB total)
        └── plugins/voicelock-audio/# Custom iOS Swift (AVAudioSession/CoreML) & Android Kotlin plugins
```

---

## Phase 1 ML Summary & Export Parity

Full zero-leakage benchmark tables and budget accounting are in [ml/BENCHMARKS.md](ml/BENCHMARKS.md) and [ml/BUDGET_LOG.md](ml/BUDGET_LOG.md).

| Artifact | Format | Size | Parity vs PyTorch FP32 | Speed (Apple M1 Pro) |
| :--- | :--- | ---: | ---: | ---: |
| `voicelock_pit_int8.onnx` | ONNX INT8 | 8.28 MB | `cos = 0.99594` | Desktop / Android CPU |
| `voicelock_campp_int8.onnx` | ONNX INT8 | 8.38 MB | VoxCeleb2 512-d | `< 12 ms` per stem |
| `VoiceLockSeparator.mlpackage` | CoreML FP16 | 14.51 MB | `cos = 0.999999` | **`91.0 ms / 320 ms` (`RTF 0.284`)** |
| **Total On-Device Bundle** | **ONNX / CoreML** | **16.66 / 22.89 MB** | **Passes `> 0.995`** | **Passes `< 35 MB`, `RTF < 0.35`** |

**Shipping Model (`VoiceLock-PIT-Pro v2` Perceptual):** Libri2Mix-noisy **`+10.78 dB`** offline / **`+8.28 dB`** live streaming, WHAMR! **`+10.22 dB`** (beats 200 MB offline Teacher by `+0.80 dB`), Realistic EN **`+8.85 dB`** abs SI-SDR (`PESQ 1.72`, `ESTOI 0.669`, `Timing F1 0.924`, `rms_ratio 0.999`), Realistic BG **`+6.76 dB`** abs SI-SDR (`PESQ 1.53`, `ESTOI 0.615`, streaming `ESTOI 0.613`). Total cloud spend: **`$47.33 / $50.00`**.

---

## Building & Running

### Prerequisites
- **Node.js `>= 22.12`** & **`pnpm`**
- **Rust `>= 1.92`** (`rustup target add aarch64-apple-ios aarch64-apple-ios-sim` for iOS)
- **Xcode** (for macOS/iOS builds) and **Android SDK / NDK** (for Android builds)

### 1. Run All Tests
```bash
# Rust DSP, Voicebook, SpeakerTracker, IsolatedAudioSink & real ONNX E2E test
cd app/src-tauri && cargo test -- --nocapture

# Frontend TypeScript strict check + Solid 2.0 production bundle
cd app && pnpm build

# Python ML unit tests
cd ml && .venv/bin/pytest
```

### 2. Run Desktop App (macOS)
```bash
cd app
pnpm tauri dev
# Or build a standalone macOS .app bundle:
pnpm tauri build --bundles app
```

### 3. Build & Run on Physical iPhone (iOS + AirPods)
Because iOS Simulator cannot emulate AirPods Bluetooth A2DP/HFP routing or Apple Neural Engine speed, run on a physical iPhone:

1. **Open the generated Xcode project** (already initialized with `UIBackgroundModes: ["audio"]`, `NSMicrophoneUsageDescription`, and `NSBluetoothAlwaysUsageDescription`):
   ```bash
   open app/src-tauri/gen/apple/voicelock.xcodeproj
   ```
2. **Select your Apple Developer Team** under *Signing & Capabilities* for target `voicelock_iOS`, and verify `VoiceLockSeparator.mlpackage` (from `ml/exports/`) and `app/src-tauri/plugins/voicelock-audio/ios/Sources/*.swift` are included in the target.
3. **Run on your connected iPhone** (`⌘R` in Xcode, or `cd app && pnpm tauri ios dev`).

### 4. Android Setup
The Kotlin audio engine (`AudioRecord` `UNPROCESSED`/`VOICE_RECOGNITION` → `AudioTrack` `USAGE_MEDIA` A2DP + `VoiceLockForegroundService` with `FOREGROUND_SERVICE_MICROPHONE`) lives in `app/src-tauri/plugins/voicelock-audio/android/`. Once Android SDK/NDK (`ANDROID_HOME`, `NDK_HOME`) are installed, run `cd app && pnpm tauri android init` and wire the plugin manifest.

---

## Physical iPhone + AirPods / Wired Headphones QA Checklist

1. **AirPods A2DP Route Verification (No 8 kHz HFP Degradation):**
   - Connect AirPods and launch VoiceLock (opens directly on **Screen 2 — Listen**).
   - Confirm the **Audio Route Pill** displays `iPhone Mic → AirPods` (wideband A2DP output using the iPhone's 48 kHz built-in microphone, *not* 8 kHz Bluetooth HFP).
   - Unplug wired headphones or remove AirPods → verify the **No headphones detected** warning banner appears immediately and acoustic feedback protection mutes output if howling occurs.
2. **Enrollment, Pre-Selection & Multi-Speaker Focus:**
   - Open **Voices** → tap **+ Teach a New Voice** → record 10–15 s of a family member (EN or BG) and optionally enroll your own voice (`This is my own voice`).
   - Return to **Listen** → confirm every saved person appears immediately (`Listening for…`) even before speaking. Tap 1 or 2 people to lock onto them while playing background restaurant chatter or a second speaker; verify **Mute My Voice**, **All Voices**, **Isolation Strength (90%)**, and **Clarity / Treble Boost (2–6 kHz)**.
   - Have an unenrolled speaker talk → verify **`Guest 1`** appears persistently, can be toggled on/off, and can be promoted via **Save**.
3. **Screen-Off Table Listening & Phone Interruption:**
   - Place the iPhone on a table facing the speaker and lock the screen → verify isolated speech continues uninterrupted (`UIBackgroundModes: audio`).
   - Receive/decline a brief call or Siri invocation → verify audio resumes cleanly afterward without requiring an app restart.
