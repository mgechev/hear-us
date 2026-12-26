use std::path::{Path, PathBuf};
use std::time::Instant;

use ort::environment::Environment;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::Tensor;
use thiserror::Error;

use crate::audio::dsp::{LogMelFbank, StftProcessor, l2_normalize};
use crate::types::{HOP_SAMPLES, SPK_EMB_DIM, STFT_BINS, STFT_FRAMES, WINDOW_SAMPLES};

#[cfg(target_os = "ios")]
extern "C" {
    fn voicelock_ios_coreml_load(compiled_model_path: *const std::ffi::c_char) -> bool;
    fn voicelock_ios_coreml_separate(
        mix_spec: *const f32,
        count: usize,
        stem0_out: *mut f32,
        stem1_out: *mut f32,
    ) -> bool;
}

#[derive(Debug, Error)]
pub enum MlError {
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("Model file missing: {0}")]
    MissingModel(String),
    #[error("Unexpected tensor shape: {0}")]
    Shape(String),
}

pub trait InferenceBackend: Send {
    fn model_name(&self) -> &str;
    fn is_loaded(&self) -> bool;
    /// Separate a 1.60 s (25,600 samples @ 16 kHz) window into 2 denoised speaker stems.
    /// Returns `(stems, rtf, latency_ms, mix_spec, n_frames)`.
    fn separate_window(
        &mut self,
        window_16k: &[f32],
    ) -> Result<([Vec<f32>; 2], f32, f32, Vec<f32>, usize), MlError>;
    /// Compute L2-normalized 512-dim speaker embedding from 16 kHz mono audio.
    fn embed_speaker(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, MlError>;
}

/// Real on-device backend: uses CoreML ANE on iOS when `VoiceLockSeparator.mlmodelc` is bundled,
/// falling back cleanly to ONNX Runtime INT8 (`VoiceLock-PIT-Pro` + `WeSpeaker CAM++`).
pub struct OnnxVoiceLockBackend {
    _env: Environment,
    separator: Option<Session>,
    use_ios_coreml: bool,
    speaker_enc: Session,
    stft: StftProcessor,
    fbank: LogMelFbank,
    name: String,
}

impl OnnxVoiceLockBackend {
    pub fn load(separator_path: &Path, campp_path: &Path) -> Result<Self, MlError> {
        if !campp_path.exists() {
            return Err(MlError::MissingModel(campp_path.display().to_string()));
        }
        let env = ort::init()
            .with_execution_providers([ort::ep::CPU::default().build()])
            .build()
            .map_err(|e| MlError::Ort(e.to_string()))?;

        let use_ios_coreml = try_load_ios_coreml(separator_path.parent());
        let separator = if use_ios_coreml {
            None
        } else {
            if !separator_path.exists() {
                return Err(MlError::MissingModel(separator_path.display().to_string()));
            }
            Some(
                Session::builder(&env)
                    .map_err(|e| MlError::Ort(e.to_string()))?
                    .with_auto_device(AutoDevicePolicy::PreferCPU)
                    .map_err(|e| MlError::Ort(e.to_string()))?
                    .with_intra_threads(4)
                    .map_err(|e| MlError::Ort(e.to_string()))?
                    .commit_from_file(separator_path)
                    .map_err(|e| MlError::Ort(e.to_string()))?,
            )
        };

        let speaker_enc = Session::builder(&env)
            .map_err(|e| MlError::Ort(e.to_string()))?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| MlError::Ort(e.to_string()))?
            .with_intra_threads(2)
            .map_err(|e| MlError::Ort(e.to_string()))?
            .commit_from_file(campp_path)
            .map_err(|e| MlError::Ort(e.to_string()))?;

        let name = if use_ios_coreml {
            "HearUs PIT-Pro CoreML ANE + CAM++".to_string()
        } else {
            "HearUs PIT-Pro INT8 + CAM++".to_string()
        };

        Ok(Self {
            _env: env,
            separator,
            use_ios_coreml,
            speaker_enc,
            stft: StftProcessor::new(),
            fbank: LogMelFbank::new(),
            name,
        })
    }
}

#[cfg(target_os = "ios")]
fn try_load_ios_coreml(base_dir: Option<&Path>) -> bool {
    let Some(dir) = base_dir else {
        return false;
    };
    for candidate in [
        dir.join("VoiceLockSeparator.mlmodelc"),
        dir.join("../VoiceLockSeparator.mlmodelc"),
    ] {
        if candidate.exists() {
            if let Ok(cpath) = std::ffi::CString::new(candidate.to_string_lossy().as_bytes()) {
                if unsafe { voicelock_ios_coreml_load(cpath.as_ptr()) } {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(not(target_os = "ios"))]
fn try_load_ios_coreml(_base_dir: Option<&Path>) -> bool {
    false
}

impl InferenceBackend for OnnxVoiceLockBackend {
    fn model_name(&self) -> &str {
        &self.name
    }

    fn is_loaded(&self) -> bool {
        true
    }

    fn separate_window(
        &mut self,
        window_16k: &[f32],
    ) -> Result<([Vec<f32>; 2], f32, f32, Vec<f32>, usize), MlError> {
        let t0 = Instant::now();
        let mut padded = vec![0.0_f32; WINDOW_SAMPLES];
        let copy_len = window_16k.len().min(WINDOW_SAMPLES);
        padded[WINDOW_SAMPLES - copy_len..]
            .copy_from_slice(&window_16k[window_16k.len() - copy_len..]);

        let (spec, n_frames) = self.stft.stft(&padded);
        if n_frames != STFT_FRAMES {
            return Err(MlError::Shape(format!("expected {STFT_FRAMES} frames, got {n_frames}")));
        }

        let (stem0, stem1) = if self.use_ios_coreml {
            run_ios_coreml_sep(&self.stft, &spec, n_frames)?
        } else {
            let sep = self
                .separator
                .as_mut()
                .ok_or_else(|| MlError::Ort("separator session unavailable".into()))?;
            let input_val = Tensor::from_array(([1_usize, 2, STFT_BINS, n_frames], spec.clone()))
                .map_err(|e| MlError::Ort(e.to_string()))?;
            let outputs = sep
                .run(ort::inputs!["mix_spec" => input_val])
                .map_err(|e| MlError::Ort(e.to_string()))?;
            let (_, s0_slice) = outputs["stem0_spec"]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Ort(e.to_string()))?;
            let (_, s1_slice) = outputs["stem1_spec"]
                .try_extract_tensor::<f32>()
                .map_err(|e| MlError::Ort(e.to_string()))?;
            (
                self.stft.istft(s0_slice, n_frames, WINDOW_SAMPLES),
                self.stft.istft(s1_slice, n_frames, WINDOW_SAMPLES),
            )
        };

        let latency_ms = t0.elapsed().as_secs_f32() * 1_000.0;
        let hop_ms = (HOP_SAMPLES as f32 / 16_000.0) * 1_000.0;
        let rtf = latency_ms / hop_ms;
        Ok(([stem0, stem1], rtf, latency_ms, spec, n_frames))
    }

    fn embed_speaker(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, MlError> {
        let (feats, n_frames) = self.fbank.compute(audio_16k);
        let tensor = Tensor::from_array(([1_usize, n_frames, 80_usize], feats))
            .map_err(|e| MlError::Ort(e.to_string()))?;
        let outputs = self
            .speaker_enc
            .run(ort::inputs!["feats" => tensor])
            .map_err(|e| MlError::Ort(e.to_string()))?;
        let (_, emb_slice) = outputs["embs"]
            .try_extract_tensor::<f32>()
            .map_err(|e| MlError::Ort(e.to_string()))?;
        let mut emb = emb_slice.to_vec();
        if emb.len() != SPK_EMB_DIM {
            return Err(MlError::Shape(format!(
                "expected {SPK_EMB_DIM}-d emb, got {}",
                emb.len()
            )));
        }
        l2_normalize(&mut emb);
        Ok(emb)
    }
}

#[cfg(target_os = "ios")]
fn run_ios_coreml_sep(
    stft: &StftProcessor,
    spec: &[f32],
    n_frames: usize,
) -> Result<(Vec<f32>, Vec<f32>), MlError> {
    let mut s0 = vec![0.0_f32; spec.len()];
    let mut s1 = vec![0.0_f32; spec.len()];
    let ok = unsafe {
        voicelock_ios_coreml_separate(spec.as_ptr(), spec.len(), s0.as_mut_ptr(), s1.as_mut_ptr())
    };
    if !ok {
        return Err(MlError::Ort("CoreML separator prediction failed".into()));
    }
    Ok((
        stft.istft(&s0, n_frames, WINDOW_SAMPLES),
        stft.istft(&s1, n_frames, WINDOW_SAMPLES),
    ))
}

#[cfg(not(target_os = "ios"))]
fn run_ios_coreml_sep(
    _stft: &StftProcessor,
    _spec: &[f32],
    _n_frames: usize,
) -> Result<(Vec<f32>, Vec<f32>), MlError> {
    Err(MlError::Ort("CoreML bridge is iOS-only".into()))
}

/// Lightweight deterministic fallback backend used if models are not bundled yet.
pub struct FallbackBackend {
    stft: StftProcessor,
}

impl FallbackBackend {
    pub fn new() -> Self {
        Self { stft: StftProcessor::new() }
    }
}

impl Default for FallbackBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceBackend for FallbackBackend {
    fn model_name(&self) -> &str {
        "Passthrough Fallback (models missing)"
    }

    fn is_loaded(&self) -> bool {
        false
    }

    fn separate_window(
        &mut self,
        window_16k: &[f32],
    ) -> Result<([Vec<f32>; 2], f32, f32, Vec<f32>, usize), MlError> {
        let mut padded = vec![0.0_f32; WINDOW_SAMPLES];
        let copy_len = window_16k.len().min(WINDOW_SAMPLES);
        padded[WINDOW_SAMPLES - copy_len..]
            .copy_from_slice(&window_16k[window_16k.len() - copy_len..]);
        let (spec, n_frames) = self.stft.stft(&padded);
        Ok(([padded, vec![0.0; WINDOW_SAMPLES]], 0.01, 3.2, spec, n_frames))
    }

    fn embed_speaker(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, MlError> {
        let mut emb = vec![0.0_f32; SPK_EMB_DIM];
        for (i, &s) in audio_16k.iter().enumerate() {
            emb[i % SPK_EMB_DIM] += s;
        }
        l2_normalize(&mut emb);
        Ok(emb)
    }
}

/// Discover bundled models across dev workspace (`ml/exports`, `resources/models`) or Tauri resource dir.
pub fn resolve_model_paths(resource_dir: Option<&Path>) -> Option<(PathBuf, PathBuf)> {
    let mut candidates = Vec::new();
    if let Some(dir) = resource_dir {
        candidates.push(dir.join("models"));
        candidates.push(dir.to_path_buf());
    }
    candidates.push(PathBuf::from("resources/models"));
    candidates.push(PathBuf::from("src-tauri/resources/models"));
    candidates.push(PathBuf::from("../ml/exports"));
    candidates.push(PathBuf::from("../../ml/exports"));

    for dir in candidates {
        let sep = dir.join("voicelock_pit_int8.onnx");
        let cam = dir.join("voicelock_campp_int8.onnx");
        if (sep.exists() || dir.join("VoiceLockSeparator.mlmodelc").exists()) && cam.exists() {
            return Some((sep, cam));
        }
    }
    None
}
