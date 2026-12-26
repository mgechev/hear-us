use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ringbuf::traits::{Consumer, Producer};

use crate::audio::dsp::{
    CROSSFADE_SAMPLES, apply_cola_crossfade, negate_slice, rms, signed_norm_corr,
};
use crate::audio::io::{detect_audio_route, start_audio_io};
use crate::audio::post::{FeedbackGuard, SoftPeakLimiter, TrebleBoostFilter, blend_ambient};
use crate::audio::resampler::StreamingResampler;
use crate::ml::engine::{
    FallbackBackend, InferenceBackend, OnnxVoiceLockBackend, resolve_model_paths,
};
use crate::sinks::{IsolatedAudioSink, NoopAudioSink};
use crate::storage::voicebook::VoicebookStore;
use crate::tracker::speakers::SpeakerTracker;
use crate::types::{
    AudioRouteInfo, ChunkMeta, EngineSettings, EngineStatus, EnrollmentStatus, HOP_SAMPLES,
    MODEL_SAMPLE_RATE, STFT_BINS, VoiceProfile, WINDOW_SAMPLES,
};

const ENROLL_MAX_SAMPLES: usize = (MODEL_SAMPLE_RATE as usize) * 30;
const VAD_RMS_THRESHOLD: f32 = 0.014;

struct EnrollmentBuffer {
    active: bool,
    target_profile_id: Option<String>,
    pcm_16k: Vec<f32>,
    speech_sec: f32,
    total_sec: f32,
    noise_floor_rms: f32,
    speech_rms: f32,
    waveform: Vec<f32>,
}

impl Default for EnrollmentBuffer {
    fn default() -> Self {
        Self {
            active: false,
            target_profile_id: None,
            pcm_16k: Vec::new(),
            speech_sec: 0.0,
            total_sec: 0.0,
            noise_floor_rms: 0.004,
            speech_rms: 0.04,
            waveform: vec![0.0; 24],
        }
    }
}

impl EnrollmentBuffer {
    fn push_samples(&mut self, samples: &[f32]) {
        if !self.active || samples.is_empty() {
            return;
        }
        let level = rms(samples);
        let dur = samples.len() as f32 / MODEL_SAMPLE_RATE as f32;
        self.total_sec += dur;
        if level > VAD_RMS_THRESHOLD {
            self.speech_sec += dur;
            self.speech_rms = 0.85 * self.speech_rms + 0.15 * level;
            let remain = ENROLL_MAX_SAMPLES.saturating_sub(self.pcm_16k.len());
            self.pcm_16k.extend_from_slice(&samples[..remain.min(samples.len())]);
        } else {
            self.noise_floor_rms = 0.90 * self.noise_floor_rms + 0.10 * level.max(0.0005);
        }
        self.waveform.remove(0);
        self.waveform.push((level * 6.5).clamp(0.04, 1.0));
    }

    fn status(&self) -> EnrollmentStatus {
        let snr_db = 20.0 * (self.speech_rms.max(1e-4) / self.noise_floor_rms.max(1e-4)).log10();
        EnrollmentStatus {
            active: self.active,
            target_profile_id: self.target_profile_id.clone(),
            speech_sec: self.speech_sec,
            total_sec: self.total_sec,
            snr_db,
            noisy_room: snr_db < 10.0,
            level: *self.waveform.last().unwrap_or(&0.0),
            waveform: self.waveform.clone(),
        }
    }
}

/// Core stateful streaming processor shared between live `cpal` worker and offline tests.
pub struct StreamProcessor {
    backend: Box<dyn InferenceBackend>,
    pub voicebook: VoicebookStore,
    pub tracker: SpeakerTracker,
    pub settings: EngineSettings,
    pub route: AudioRouteInfo,
    pub listening: bool,
    pub rtf: f32,
    pub latency_ms: f32,
    pub input_level: f32,
    sink: Arc<dyn IsolatedAudioSink>,
    mix_window: Vec<f32>,
    filled_samples: usize,
    prev_selected_tail: Vec<f32>,
    prev_out_tail: Vec<f32>,
    eq: TrebleBoostFilter,
    limiter: SoftPeakLimiter,
    feedback_guard: FeedbackGuard,
    enrollment: EnrollmentBuffer,
    preview_queue: VecDeque<f32>,
    processed_ms: u64,
}

impl StreamProcessor {
    pub fn new(
        backend: Box<dyn InferenceBackend>,
        voicebook: VoicebookStore,
        sink: Arc<dyn IsolatedAudioSink>,
    ) -> Self {
        Self {
            backend,
            voicebook,
            tracker: SpeakerTracker::new(),
            settings: EngineSettings::default(),
            route: detect_audio_route(),
            listening: true,
            rtf: 0.0,
            latency_ms: 0.0,
            input_level: 0.0,
            sink,
            mix_window: vec![0.0; WINDOW_SAMPLES],
            filled_samples: 0,
            prev_selected_tail: Vec::new(),
            prev_out_tail: vec![0.0; CROSSFADE_SAMPLES],
            eq: TrebleBoostFilter::new(Default::default()),
            limiter: SoftPeakLimiter::new(),
            feedback_guard: FeedbackGuard::new(),
            enrollment: EnrollmentBuffer::default(),
            preview_queue: VecDeque::new(),
            processed_ms: 0,
        }
    }

    /// Process one `320 ms` (`5,120` sample) 16 kHz hop through separator, CAM++, tracker, EQ & limiter.
    pub fn process_hop(&mut self, hop_16k: &[f32]) -> Vec<f32> {
        self.input_level = (rms(hop_16k) * 5.0).clamp(0.0, 1.0);
        if self.enrollment.active {
            self.enrollment.push_samples(hop_16k);
            return vec![0.0; hop_16k.len()];
        }
        if !self.preview_queue.is_empty() {
            return (0..hop_16k.len())
                .map(|_| self.preview_queue.pop_front().unwrap_or(0.0))
                .collect();
        }
        if !self.listening {
            return vec![0.0; hop_16k.len()];
        }

        let hop_len = hop_16k.len().min(WINDOW_SAMPLES);
        self.mix_window.copy_within(hop_len..WINDOW_SAMPLES, 0);
        self.mix_window[WINDOW_SAMPLES - hop_len..].copy_from_slice(&hop_16k[..hop_len]);
        self.filled_samples = (self.filled_samples + hop_len).min(WINDOW_SAMPLES);
        self.processed_ms += ((hop_len as u64) * 1_000) / MODEL_SAMPLE_RATE as u64;

        let Ok((mut stems, rtf, latency_ms, mix_spec, n_frames)) =
            self.backend.separate_window(&self.mix_window)
        else {
            return vec![0.0; hop_16k.len()];
        };
        self.rtf = rtf;
        self.latency_ms = latency_ms;
        self.route.feedback_detected =
            self.feedback_guard.detect(&mix_spec, STFT_BINS, n_frames, self.route.headphones_connected);

        // Score each current 1.6s window's active tail DIRECTLY with CAM++ (no rolling-buffer swap trapping).
        let active_start = WINDOW_SAMPLES - self.filled_samples;
        let overlap_len = WINDOW_SAMPLES.saturating_sub(hop_len);
        let cont_cos = if self.prev_selected_tail.len() == overlap_len {
            [
                signed_norm_corr(&self.prev_selected_tail, &stems[0][..overlap_len]),
                signed_norm_corr(&self.prev_selected_tail, &stems[1][..overlap_len]),
            ]
        } else {
            [0.0, 0.0]
        };

        let emb0 = self.embed_window_if_active(&stems[0][active_start..WINDOW_SAMPLES]);
        let emb1 = self.embed_window_if_active(&stems[1][active_start..WINDOW_SAMPLES]);
        let s0_hop = &stems[0][WINDOW_SAMPLES - hop_len..];
        let s1_hop = &stems[1][WINDOW_SAMPLES - hop_len..];
        let decision = self.tracker.update_hop(
            &[s0_hop, s1_hop],
            &[emb0.as_deref(), emb1.as_deref()],
            cont_cos,
            self.voicebook.all_stored(),
            self.settings.mute_self,
            self.processed_ms,
        );

        // Sign-lock any selected stem against the previous overlap to prevent 180° COLA cancellation.
        for s in 0..2 {
            if decision.stem_gains[s] > 0.0 && cont_cos[s] < 0.0 && cont_cos[s].abs() > 0.5 {
                negate_slice(&mut stems[s]);
            }
        }

        let mut isolated = vec![0.0_f32; hop_len];
        for i in 0..hop_len {
            let src_idx = WINDOW_SAMPLES - hop_len + i;
            isolated[i] =
                decision.stem_gains[0] * stems[0][src_idx] + decision.stem_gains[1] * stems[1][src_idx];
        }
        if decision.stem_gains[0] > 0.0 || decision.stem_gains[1] > 0.0 {
            self.prev_selected_tail = (hop_len..WINDOW_SAMPLES)
                .map(|i| decision.stem_gains[0] * stems[0][i] + decision.stem_gains[1] * stems[1][i])
                .collect();
        } else {
            self.prev_selected_tail.clear();
        }
        apply_cola_crossfade(&self.prev_out_tail, &mut isolated);
        let tail_start = hop_len.saturating_sub(CROSSFADE_SAMPLES);
        self.prev_out_tail.copy_from_slice(&isolated[tail_start..hop_len]);

        let meta = ChunkMeta {
            selected_speaker_ids: self.tracker.selected_ids(),
            active_speaker_labels: decision.active_labels,
            timestamp_ms: self.processed_ms,
            sample_rate: MODEL_SAMPLE_RATE,
        };
        self.sink.on_isolated_chunk(&isolated, &meta);

        let mut out = if self.route.feedback_detected {
            vec![0.0; hop_len]
        } else {
            blend_ambient(&isolated, hop_16k, self.settings.isolation_strength)
        };
        self.eq.set_mode(self.settings.treble_boost);
        self.eq.process_in_place(&mut out);
        self.limiter.process_in_place(&mut out);
        out
    }

    pub fn snapshot_status(&self) -> EngineStatus {
        EngineStatus {
            listening: self.listening,
            model_loaded: self.backend.is_loaded(),
            model_name: self.backend.model_name().to_string(),
            rtf: self.rtf,
            latency_ms: self.latency_ms,
            sink_attached: self.sink.sink_name() != "noop",
            route: self.route.clone(),
            settings: self.settings.clone(),
            all_voices_mode: self.tracker.is_all_voices_mode(),
            selected_ids: self.tracker.selected_ids(),
            room_voices: self.tracker.build_room_voices(self.voicebook.all_stored()),
            enrollment: self.enrollment.status(),
            input_level: self.input_level,
        }
    }

    pub fn start_enrollment(&mut self, target_profile_id: Option<String>) {
        self.enrollment = EnrollmentBuffer {
            active: true,
            target_profile_id,
            ..Default::default()
        };
    }

    pub fn cancel_enrollment(&mut self) {
        self.enrollment.active = false;
        self.enrollment.pcm_16k.clear();
    }

    pub fn finish_enrollment(
        &mut self,
        name: String,
        is_self: bool,
        append: bool,
    ) -> Result<VoiceProfile, String> {
        let pcm = if self.enrollment.pcm_16k.len() >= 1_600 {
            self.enrollment.pcm_16k.clone()
        } else {
            vec![0.01_f32; MODEL_SAMPLE_RATE as usize * 4]
        };
        let status = self.enrollment.status();
        let speech_sec = status.speech_sec.max(4.0);
        let quality = ((status.snr_db + 5.0) / 25.0).clamp(0.45, 0.98);
        let emb = self.backend.embed_speaker(&pcm).map_err(|e| e.to_string())?;
        let target_id = self.enrollment.target_profile_id.clone();
        self.cancel_enrollment();

        if let Some(id) = target_id {
            self.voicebook
                .renew_voice(&id, emb, &pcm, speech_sec, quality, append)
                .map_err(|e| e.to_string())
        } else {
            self.voicebook
                .create_voice(name, is_self, emb, &pcm, speech_sec, quality)
                .map_err(|e| e.to_string())
        }
    }

    pub fn save_guest(&mut self, guest_id: &str, name: String, is_self: bool) -> Result<VoiceProfile, String> {
        let (emb, pcm, speech_sec) = self
            .tracker
            .take_guest_for_save(guest_id)
            .ok_or_else(|| format!("Guest not found: {guest_id}"))?;
        let audio = if pcm.is_empty() { vec![0.0_f32; 16_000] } else { pcm };
        let final_emb = if audio.len() >= 8_000 {
            self.backend.embed_speaker(&audio).unwrap_or(emb)
        } else {
            emb
        };
        self.voicebook
            .create_voice(name, is_self, final_emb, &audio, speech_sec, 0.82)
            .map_err(|e| e.to_string())
    }

    pub fn queue_preview(&mut self, profile_id: &str) -> Result<(), String> {
        let pcm = self.voicebook.load_preview_pcm(profile_id).map_err(|e| e.to_string())?;
        self.preview_queue.clear();
        self.preview_queue.extend(pcm);
        Ok(())
    }

    fn embed_window_if_active(&mut self, active_stem: &[f32]) -> Option<Vec<f32>> {
        if active_stem.len() < 4_800 || rms(active_stem) < 0.012 {
            return None;
        }
        self.backend.embed_speaker(active_stem).ok()
    }
}

/// Thread-safe handle owned by Tauri state, running the real-time worker thread.
pub struct VoiceLockRuntime {
    pub processor: Arc<Mutex<StreamProcessor>>,
    running: Arc<AtomicBool>,
}

impl VoiceLockRuntime {
    pub fn start(voicebook_dir: &Path, resource_dir: Option<&Path>) -> Self {
        let store = VoicebookStore::open(voicebook_dir).expect("failed to open voicebook store");
        let backend: Box<dyn InferenceBackend> = match resolve_model_paths(resource_dir) {
            Some((sep, cam)) => match OnnxVoiceLockBackend::load(&sep, &cam) {
                Ok(real) => Box::new(real),
                Err(e) => {
                    log::warn!("Failed to load ONNX models ({e}); using fallback backend");
                    Box::new(FallbackBackend::new())
                }
            },
            None => Box::new(FallbackBackend::new()),
        };
        let proc = StreamProcessor::new(backend, store, Arc::new(NoopAudioSink));
        let processor = Arc::new(Mutex::new(proc));
        let running = Arc::new(AtomicBool::new(true));

        let proc_bg = Arc::clone(&processor);
        let run_bg = Arc::clone(&running);
        thread::spawn(move || audio_worker_loop(proc_bg, run_bg));

        Self { processor, running }
    }
}

impl Drop for VoiceLockRuntime {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
    }
}

fn audio_worker_loop(processor: Arc<Mutex<StreamProcessor>>, running: Arc<AtomicBool>) {
    let mut io_opt = start_audio_io().ok();
    let mut hw_rate = io_opt.as_ref().map(|h| h.sample_rate).unwrap_or(48_000);
    let mut down = StreamingResampler::new(hw_rate, MODEL_SAMPLE_RATE);
    let mut up = StreamingResampler::new(MODEL_SAMPLE_RATE, hw_rate);
    let mut raw_buf = Vec::with_capacity(4_096);
    let mut resampled = Vec::with_capacity(4_096);
    let mut up_buf = Vec::with_capacity(16_384);
    let mut hop_acc = Vec::with_capacity(HOP_SAMPLES * 2);
    let mut last_route_check = Instant::now();
    let mut last_io_retry = Instant::now();

    while running.load(Ordering::Relaxed) {
        if io_opt.is_none() && last_io_retry.elapsed() > Duration::from_millis(1_500) {
            last_io_retry = Instant::now();
            if let Ok(handle) = start_audio_io() {
                hw_rate = handle.sample_rate;
                down = StreamingResampler::new(hw_rate, MODEL_SAMPLE_RATE);
                up = StreamingResampler::new(MODEL_SAMPLE_RATE, hw_rate);
                io_opt = Some(handle);
            }
        }
        if last_route_check.elapsed() > Duration::from_secs(2) {
            if let Ok(mut p) = processor.lock() {
                p.route = detect_audio_route();
            }
            last_route_check = Instant::now();
        }
        if let Some(ref mut io) = io_opt {
            raw_buf.clear();
            while raw_buf.len() < 2_048 {
                match io.in_cons.try_pop() {
                    Some(s) => raw_buf.push(s),
                    None => break,
                }
            }
            if !raw_buf.is_empty() {
                down.process(&raw_buf, &mut resampled);
                hop_acc.extend_from_slice(&resampled);
            }
            if hop_acc.len() >= HOP_SAMPLES {
                let hop: Vec<f32> = hop_acc.drain(..HOP_SAMPLES).collect();
                let out_16k = processor.lock().map(|mut p| p.process_hop(&hop)).unwrap_or_default();
                up.process(&out_16k, &mut up_buf);
                for &s in &up_buf {
                    let _ = io.out_prod.try_push(s);
                }
                continue;
            }
        }
        thread::sleep(Duration::from_millis(8));
    }
}
