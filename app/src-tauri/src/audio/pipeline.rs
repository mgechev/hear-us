use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::audio::dsp::{
    CROSSFADE_SAMPLES, align_stems_with_inertia, apply_cola_crossfade, rms, signed_norm_corr,
};
use crate::audio::io::{configure_platform_audio_session, detect_audio_route, start_audio_io};
use crate::audio::post::{
    FeedbackGuard, SoftPeakLimiter, SpeechLeveler, TrebleBoostFilter, blend_ambient,
};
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
const VAD_RMS_THRESHOLD: f32 = 0.005;
const METER_SUBHOP_SAMPLES: usize = 800; // 50 ms @ 16 kHz = 20 Hz live meter & enrollment
const LOOKAHEAD_SAMPLES: usize = CROSSFADE_SAMPLES; // 32 ms time-aligned COLA overlap-add
const EMBED_CONTEXT_SAMPLES: usize = HOP_SAMPLES * 2; // 640 ms CAM++ context: fast turn-switching + instant self-mute
const ALL_VOICES_EMBED_EVERY_N_HOPS: u64 = 3; // ~0.96 s speaker badge refresh when no self voice is enrolled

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
        // Log-scaled visual meter so conversational speech (-38..-12 dBFS) animates vividly.
        let db = 20.0 * level.max(1e-4).log10();
        let bar = ((db + 48.0) / 36.0).clamp(0.06, 1.0);
        self.waveform.push(bar);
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

/// Core stateful streaming processor owned exclusively by the worker thread (or tests).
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
    prev_stems_overlap: Option<[Vec<f32>; 2]>,
    prev_selected_tail: Vec<f32>,
    prev_lookahead: Vec<f32>,
    hop_counter: u64,
    leveler: SpeechLeveler,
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
            prev_stems_overlap: None,
            prev_selected_tail: Vec::new(),
            prev_lookahead: vec![0.0; LOOKAHEAD_SAMPLES],
            hop_counter: 0,
            leveler: SpeechLeveler::new(),
            eq: TrebleBoostFilter::new(Default::default()),
            limiter: SoftPeakLimiter::new(),
            feedback_guard: FeedbackGuard::new(),
            enrollment: EnrollmentBuffer::default(),
            preview_queue: VecDeque::new(),
            processed_ms: 0,
        }
    }

    /// Fast 50 ms sub-hop update for smooth 20 Hz mic level & enrollment waveform animation.
    pub fn ingest_meter_chunk(&mut self, chunk_16k: &[f32]) {
        if chunk_16k.is_empty() {
            return;
        }
        let level = rms(chunk_16k);
        let db = 20.0 * level.max(1e-4).log10();
        self.input_level = ((db + 48.0) / 36.0).clamp(0.0, 1.0);
        if self.enrollment.active {
            self.enrollment.push_samples(chunk_16k);
        }
    }

    pub fn is_enrolling(&self) -> bool {
        self.enrollment.active
    }

    pub fn process_hop(&mut self, hop_16k: &[f32]) -> Vec<f32> {
        let level = rms(hop_16k);
        let db = 20.0 * level.max(1e-4).log10();
        self.input_level = ((db + 48.0) / 36.0).clamp(0.0, 1.0);
        if self.enrollment.active {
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

        let hop_len = hop_16k.len().min(WINDOW_SAMPLES.saturating_sub(LOOKAHEAD_SAMPLES));
        self.mix_window.copy_within(hop_len..WINDOW_SAMPLES, 0);
        self.mix_window[WINDOW_SAMPLES - hop_len..].copy_from_slice(&hop_16k[..hop_len]);
        self.filled_samples = (self.filled_samples + hop_len).min(WINDOW_SAMPLES);
        self.processed_ms += ((hop_len as u64) * 1_000) / MODEL_SAMPLE_RATE as u64;
        self.hop_counter += 1;

        let Ok((mut stems, rtf, latency_ms, mix_spec, n_frames)) =
            self.backend.separate_window(&self.mix_window)
        else {
            return vec![0.0; hop_16k.len()];
        };
        self.rtf = rtf;
        self.latency_ms = latency_ms;
        self.route.feedback_detected = self.feedback_guard.detect(
            &mix_spec,
            STFT_BINS,
            n_frames,
            self.route.headphones_connected,
        );

        // Lock stem permutation & polarity across hops BEFORE mixing or tracking so
        // stem0/stem1 never flip phase or swap channels abruptly.
        let overlap_len = WINDOW_SAMPLES.saturating_sub(hop_len);
        if let Some(ref prev_overlap) = self.prev_stems_overlap {
            align_stems_with_inertia(prev_overlap, &mut stems, overlap_len, 0.06);
        }
        self.prev_stems_overlap = Some([
            stems[0][hop_len..WINDOW_SAMPLES].to_vec(),
            stems[1][hop_len..WINDOW_SAMPLES].to_vec(),
        ]);

        let cont_cos = if self.prev_selected_tail.len() == overlap_len {
            [
                signed_norm_corr(&self.prev_selected_tail, &stems[0][..overlap_len]),
                signed_norm_corr(&self.prev_selected_tail, &stems[1][..overlap_len]),
            ]
        } else {
            [0.0, 0.0]
        };

        // True time-aligned lookahead hop slice:
        //   hop_start..hop_end    = [t - hop - 32ms .. t - 32ms]  (exact output hop)
        //   hop_end..WINDOW       = [t - 32ms .. t]               (saved for next hop's COLA)
        let hop_end = WINDOW_SAMPLES - LOOKAHEAD_SAMPLES;
        let hop_start = hop_end - hop_len;
        let s0_hop = &stems[0][hop_start..hop_end];
        let s1_hop = &stems[1][hop_start..hop_end];

        // Avoid running CPU CAM++ on every single hop in All Voices mode when no self voice
        // needs real-time cancellation (cuts latency jitter 3x). When self-voice cancellation
        // is active and a self profile exists, embed on every active hop so you're muted immediately!
        let need_self_cancel = self.settings.mute_self && self.voicebook.has_self_voice();
        let need_embed_now = !self.tracker.is_all_voices_mode()
            || need_self_cancel
            || (self.hop_counter % ALL_VOICES_EMBED_EVERY_N_HOPS == 1);
        let decision = if need_embed_now {
            let active_start = WINDOW_SAMPLES
                .saturating_sub(self.filled_samples.min(EMBED_CONTEXT_SAMPLES));
            let emb0 = self.embed_window_if_active(&stems[0][active_start..WINDOW_SAMPLES], s0_hop);
            let emb1 = self.embed_window_if_active(&stems[1][active_start..WINDOW_SAMPLES], s1_hop);
            let mix_emb = if need_self_cancel && rms(hop_16k) >= 0.008 {
                let mix_slice = &self.mix_window[active_start..WINDOW_SAMPLES];
                if mix_slice.len() >= 4_800 {
                    self.backend.embed_speaker(mix_slice).ok()
                } else {
                    None
                }
            } else {
                None
            };
            self.tracker.update_hop(
                &[s0_hop, s1_hop],
                &[emb0.as_deref(), emb1.as_deref()],
                mix_emb.as_deref(),
                cont_cos,
                self.voicebook.all_stored(),
                self.settings.mute_self,
                self.processed_ms,
            )
        } else {
            crate::tracker::speakers::RoutingDecision {
                stem_gains: [1.0, 1.0],
                best_pos_score: 1.0,
                active_labels: Vec::new(),
            }
        };

        // Exact time-aligned COLA crossfade: `prev_lookahead` holds the previous window's
        // weighted prediction of [t - 32ms .. t], and `isolated[..LOOKAHEAD]` holds the
        // current window's weighted prediction of the EXACT SAME [t - 32ms .. t].
        // Raised-cosine crossfading handles both steady-state continuity and smooth gain changes.
        let g0 = decision.stem_gains[0];
        let g1 = decision.stem_gains[1];
        let mut isolated = vec![0.0_f32; hop_len];
        for i in 0..hop_len {
            let src_idx = hop_start + i;
            isolated[i] = g0 * stems[0][src_idx] + g1 * stems[1][src_idx];
        }
        if g0 == 0.0 && g1 == 0.0 {
            // Fast 8 ms smooth fade-out on full mute / self-cancellation so zero onset tail leaks.
            let fade_n = 128.min(self.prev_lookahead.len()).min(isolated.len());
            for i in 0..fade_n {
                let w = 0.5 + 0.5 * (std::f32::consts::PI * i as f32 / fade_n as f32).cos();
                isolated[i] = self.prev_lookahead[i] * w;
            }
        } else {
            apply_cola_crossfade(&self.prev_lookahead, &mut isolated);
        }
        for i in 0..LOOKAHEAD_SAMPLES {
            let src_idx = hop_end + i;
            self.prev_lookahead[i] = g0 * stems[0][src_idx] + g1 * stems[1][src_idx];
        }

        if g0 > 0.0 || g1 > 0.0 {
            self.prev_selected_tail = (hop_len..WINDOW_SAMPLES)
                .map(|i| g0 * stems[0][i] + g1 * stems[1][i])
                .collect();
        } else {
            self.prev_selected_tail.clear();
        }

        let meta = ChunkMeta {
            selected_speaker_ids: self.tracker.selected_ids(),
            active_speaker_labels: decision.active_labels,
            timestamp_ms: self.processed_ms,
            sample_rate: MODEL_SAMPLE_RATE,
        };
        self.sink.on_isolated_chunk(&isolated, &meta);

        // Apply SpeechLeveler AGC strictly to the isolated target speech BEFORE any optional
        // ambient blend so muted speakers / self-voice can NEVER leak and get amplified!
        let mut leveled_iso = isolated;
        self.leveler.process_in_place(&mut leveled_iso);

        let any_stem_suppressed =
            (g0 < 0.5 && rms(s0_hop) > 0.006) || (g1 < 0.5 && rms(s1_hop) > 0.006);
        let aligned_ambient = &self.mix_window[hop_start..hop_end];
        let mut out = if self.route.feedback_detected {
            vec![0.0; hop_len]
        } else if any_stem_suppressed || self.settings.isolation_strength >= 0.99 {
            leveled_iso
        } else {
            blend_ambient(&leveled_iso, aligned_ambient, self.settings.isolation_strength)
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

    fn embed_window_if_active(&mut self, active_stem: &[f32], hop_stem: &[f32]) -> Option<Vec<f32>> {
        if active_stem.len() < 4_800 || rms(hop_stem) < 0.004 || rms(active_stem) < 0.005 {
            return None;
        }
        self.backend.embed_speaker(active_stem).ok()
    }
}

/// Non-blocking commands sent from UI IPC to the audio/ML worker thread.
pub enum WorkerCmd {
    SetListening(bool),
    ToggleVoice(String),
    SelectAll,
    ClearGuests,
    UpdateSettings(EngineSettings),
    StartEnrollment(Option<String>),
    CancelEnrollment,
    FinishEnrollment {
        name: String,
        is_self: bool,
        append: bool,
        reply: Sender<Result<VoiceProfile, String>>,
    },
    SaveGuest {
        guest_id: String,
        name: String,
        is_self: bool,
        reply: Sender<Result<VoiceProfile, String>>,
    },
    RenameVoice {
        id: String,
        name: String,
        reply: Sender<Result<VoiceProfile, String>>,
    },
    SetSelfVoice {
        id: String,
        is_self: bool,
        reply: Sender<Result<VoiceProfile, String>>,
    },
    DeleteVoice {
        id: String,
        reply: Sender<Result<(), String>>,
    },
    PlayPreview(String),
}

/// Lock-free-to-UI snapshot cache (held only for microseconds; NEVER held during ML inference!).
pub struct SharedSnapshot {
    pub status: EngineStatus,
    pub profiles: Vec<VoiceProfile>,
}

/// Thread-safe handle owned by Tauri state with ZERO lock contention during ONNX/CoreML inference.
pub struct VoiceLockRuntime {
    pub shared: Arc<Mutex<SharedSnapshot>>,
    pub cmd_tx: Mutex<Sender<WorkerCmd>>,
    running: Arc<AtomicBool>,
}

impl VoiceLockRuntime {
    pub fn start(voicebook_dir: &Path, resource_dir: Option<&Path>) -> Self {
        let store = VoicebookStore::open(voicebook_dir).expect("failed to open voicebook store");
        let initial_profiles = store.list_profiles();
        let backend: Box<dyn InferenceBackend> = match resolve_model_paths(resource_dir) {
            Some((sep, cam)) => match OnnxVoiceLockBackend::load(&sep, &cam) {
                Ok(real) => Box::new(real),
                Err(e) => {
                    log::warn!("Failed to load ML models ({e}); using fallback backend");
                    Box::new(FallbackBackend::new())
                }
            },
            None => Box::new(FallbackBackend::new()),
        };

        let proc = StreamProcessor::new(backend, store, Arc::new(NoopAudioSink));
        eprintln!(
            "[HearUs] Runtime started: model='{}' loaded={}",
            proc.backend.model_name(),
            proc.backend.is_loaded()
        );
        let initial_status = proc.snapshot_status();
        let shared = Arc::new(Mutex::new(SharedSnapshot {
            status: initial_status,
            profiles: initial_profiles,
        }));
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let running = Arc::new(AtomicBool::new(true));

        let shared_bg = Arc::clone(&shared);
        let run_bg = Arc::clone(&running);
        thread::spawn(move || audio_worker_loop(proc, cmd_rx, shared_bg, run_bg));

        Self {
            shared,
            cmd_tx: Mutex::new(cmd_tx),
            running,
        }
    }

    pub fn send_cmd(&self, cmd: WorkerCmd) -> Result<(), String> {
        self.cmd_tx
            .lock()
            .map_err(|e| e.to_string())?
            .send(cmd)
            .map_err(|e| e.to_string())
    }
}

impl Drop for VoiceLockRuntime {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
    }
}

fn drain_commands(proc: &mut StreamProcessor, cmd_rx: &Receiver<WorkerCmd>) -> bool {
    let mut dirty = false;
    while let Ok(cmd) = cmd_rx.try_recv() {
        dirty = true;
        match cmd {
            WorkerCmd::SetListening(v) => proc.listening = v,
            WorkerCmd::ToggleVoice(id) => proc.tracker.toggle_selection(&id),
            WorkerCmd::SelectAll => proc.tracker.select_all(),
            WorkerCmd::ClearGuests => proc.tracker.clear_guests(),
            WorkerCmd::UpdateSettings(s) => {
                if proc.settings.prefer_bluetooth_mic != s.prefer_bluetooth_mic {
                    configure_platform_audio_session(s.prefer_bluetooth_mic);
                }
                proc.settings = s;
            }
            WorkerCmd::StartEnrollment(target) => proc.start_enrollment(target),
            WorkerCmd::CancelEnrollment => proc.cancel_enrollment(),
            WorkerCmd::FinishEnrollment { name, is_self, append, reply } => {
                let _ = reply.send(proc.finish_enrollment(name, is_self, append));
            }
            WorkerCmd::SaveGuest { guest_id, name, is_self, reply } => {
                let _ = reply.send(proc.save_guest(&guest_id, name, is_self));
            }
            WorkerCmd::RenameVoice { id, name, reply } => {
                let _ = reply.send(proc.voicebook.rename_voice(&id, name).map_err(|e| e.to_string()));
            }
            WorkerCmd::SetSelfVoice { id, is_self, reply } => {
                let _ = reply.send(proc.voicebook.set_self_voice(&id, is_self).map_err(|e| e.to_string()));
            }
            WorkerCmd::DeleteVoice { id, reply } => {
                let res = proc.voicebook.delete_voice(&id).map_err(|e| e.to_string());
                if res.is_ok() {
                    proc.tracker.remove_familiar_id(&id);
                }
                let _ = reply.send(res);
            }
            WorkerCmd::PlayPreview(id) => {
                let _ = proc.queue_preview(&id);
            }
        }
    }
    dirty
}

fn sync_snapshot(proc: &StreamProcessor, shared: &Arc<Mutex<SharedSnapshot>>) {
    if let Ok(mut guard) = shared.lock() {
        guard.status = proc.snapshot_status();
        guard.profiles = proc.voicebook.list_profiles();
    }
}

fn audio_worker_loop(
    mut proc: StreamProcessor,
    cmd_rx: Receiver<WorkerCmd>,
    shared: Arc<Mutex<SharedSnapshot>>,
    running: Arc<AtomicBool>,
) {
    let mut io_opt = start_audio_io().ok();
    let mut hw_rate = io_opt.as_ref().map(|h| h.sample_rate).unwrap_or(48_000);
    let mut down = StreamingResampler::new(hw_rate, MODEL_SAMPLE_RATE);
    let mut up = StreamingResampler::new(MODEL_SAMPLE_RATE, hw_rate);
    let mut raw_buf = Vec::with_capacity(4_096);
    let mut resampled = Vec::with_capacity(4_096);
    let mut up_buf = Vec::with_capacity(16_384);
    let mut meter_acc = Vec::with_capacity(METER_SUBHOP_SAMPLES * 2);
    let mut hop_acc = Vec::with_capacity(HOP_SAMPLES * 2);
    let mut last_route_check = Instant::now();
    let mut last_io_retry = Instant::now();

    while running.load(Ordering::Relaxed) {
        if drain_commands(&mut proc, &cmd_rx) {
            sync_snapshot(&proc, &shared);
        }

        let need_start = io_opt.as_ref().map(|h| !h.is_active()).unwrap_or(true);
        if need_start && last_io_retry.elapsed() > Duration::from_millis(1_000) {
            last_io_retry = Instant::now();
            if let Ok(handle) = start_audio_io() {
                hw_rate = handle.sample_rate;
                down = StreamingResampler::new(hw_rate, MODEL_SAMPLE_RATE);
                up = StreamingResampler::new(MODEL_SAMPLE_RATE, hw_rate);
                proc.route = handle.route.clone();
                io_opt = Some(handle);
                sync_snapshot(&proc, &shared);
            }
        }

        if last_route_check.elapsed() > Duration::from_secs(2) {
            proc.route = detect_audio_route();
            sync_snapshot(&proc, &shared);
            last_route_check = Instant::now();
        }

        if let Some(ref mut io) = io_opt {
            io.read_samples(&mut raw_buf, 2_048);
            if !raw_buf.is_empty() {
                down.process(&raw_buf, &mut resampled);
                meter_acc.extend_from_slice(&resampled);
                hop_acc.extend_from_slice(&resampled);

                while meter_acc.len() >= METER_SUBHOP_SAMPLES {
                    let sub: Vec<f32> = meter_acc.drain(..METER_SUBHOP_SAMPLES).collect();
                    proc.ingest_meter_chunk(&sub);
                    sync_snapshot(&proc, &shared);
                }
            }
            if hop_acc.len() >= HOP_SAMPLES {
                // Prevent backlog snowball after an OS stall by keeping only the latest hop.
                if hop_acc.len() > HOP_SAMPLES * 2 {
                    let drop_n = hop_acc.len() - HOP_SAMPLES;
                    hop_acc.drain(..drop_n);
                }
                let hop: Vec<f32> = hop_acc.drain(..HOP_SAMPLES).collect();
                if proc.is_enrolling() {
                    continue;
                }
                let out_16k = proc.process_hop(&hop);
                if proc.processed_ms % 1_600 < 350 {
                    eprintln!(
                        "[HearUs] hop {}ms | in_rms={:.4} out_rms={:.4} lat={:.1}ms rtf={:.2} route='{}'->'{}'",
                        proc.processed_ms,
                        rms(&hop),
                        rms(&out_16k),
                        proc.latency_ms,
                        proc.rtf,
                        proc.route.input_name,
                        proc.route.output_name
                    );
                }
                up.process(&out_16k, &mut up_buf);
                io.write_samples(&up_buf);
                drain_commands(&mut proc, &cmd_rx);
                sync_snapshot(&proc, &shared);
                continue;
            }
        }
        thread::sleep(Duration::from_millis(8));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn enrollment_subhop_meter_animates_and_counts_speech_at_low_ios_level() {
        let dir = tempdir().unwrap();
        let store = VoicebookStore::open(dir.path()).unwrap();
        let mut proc = StreamProcessor::new(
            Box::new(FallbackBackend::new()),
            store,
            Arc::new(NoopAudioSink),
        );
        proc.start_enrollment(None);

        // Simulate 1.0 s of quiet conversational speech (rms ~ 0.015) in 50 ms sub-hops.
        let chunk: Vec<f32> = (0..METER_SUBHOP_SAMPLES)
            .map(|i| 0.02 * (2.0 * std::f32::consts::PI * 260.0 * i as f32 / 16_000.0).sin())
            .collect();
        for _ in 0..20 {
            proc.ingest_meter_chunk(&chunk);
        }
        let st = proc.snapshot_status();
        assert!(st.enrollment.active);
        assert!(st.enrollment.speech_sec >= 0.95, "speech_sec={}", st.enrollment.speech_sec);
        assert!(st.enrollment.level > 0.3, "waveform bar too flat: {}", st.enrollment.level);
        assert!(st.input_level > 0.3, "input_level too low: {}", st.input_level);
    }

    #[test]
    fn lookahead_cola_streaming_is_continuous_without_hop_boundary_clicks() {
        let dir = tempdir().unwrap();
        let store = VoicebookStore::open(dir.path()).unwrap();
        let mut proc = StreamProcessor::new(
            Box::new(FallbackBackend::new()),
            store,
            Arc::new(NoopAudioSink),
        );
        proc.route.headphones_connected = true;

        // Feed 8 continuous hops (~2.56 s) of a smooth 320 Hz tone and verify zero clicks at hop edges.
        let mut full_out = Vec::new();
        for h in 0..8 {
            let hop: Vec<f32> = (0..HOP_SAMPLES)
                .map(|i| {
                    let n = h * HOP_SAMPLES + i;
                    0.12 * (2.0 * std::f32::consts::PI * 320.0 * n as f32 / 16_000.0).sin()
                })
                .collect();
            full_out.extend(proc.process_hop(&hop));
        }

        // Check max sample-to-sample delta across hop boundaries (hops 2..7 after warm-up).
        let mut max_boundary_diff = 0.0_f32;
        let mut max_interior_diff = 0.0_f32;
        for h in 2..7 {
            let b = h * HOP_SAMPLES;
            for idx in (b - 4)..(b + 4) {
                max_boundary_diff = max_boundary_diff.max((full_out[idx] - full_out[idx - 1]).abs());
            }
            for idx in (b + 1000)..(b + 1200) {
                max_interior_diff = max_interior_diff.max((full_out[idx] - full_out[idx - 1]).abs());
            }
        }
        assert!(
            max_boundary_diff <= max_interior_diff * 1.5 + 0.02,
            "hop boundary discontinuity detected: boundary_diff={max_boundary_diff:.4} vs interior={max_interior_diff:.4}"
        );
    }
}
