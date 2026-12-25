use std::path::PathBuf;
use std::sync::Arc;

use tempfile::tempdir;
use voicelock_lib::audio::dsp::rms;
use voicelock_lib::audio::pipeline::StreamProcessor;
use voicelock_lib::ml::engine::{InferenceBackend, OnnxVoiceLockBackend};
use voicelock_lib::sinks::{BufferAudioSink, IsolatedAudioSink};
use voicelock_lib::storage::voicebook::VoicebookStore;
use voicelock_lib::types::{HOP_SAMPLES, SPK_EMB_DIM};

fn find_sample_wav() -> Option<PathBuf> {
    let candidates = [
        "../../ml/benchmarks/samples/pit_pro/samples/whamr_test_000_before.wav",
        "../../ml/benchmarks/samples/pit_pro/samples/bg_cocktail_000_before.wav",
        "../../ml/benchmarks/samples/composite_teacher/samples/whamr_test_000_before.wav",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn read_wav_f32(path: &PathBuf) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("failed to open sample wav");
    match reader.spec().sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .filter_map(Result::ok)
            .map(|s| s as f32 / 32_768.0)
            .collect(),
        hound::SampleFormat::Float => reader.samples::<f32>().filter_map(Result::ok).collect(),
    }
}

#[test]
fn real_onnx_end_to_end_streaming_isolation_and_sink() {
    let sep_path = PathBuf::from("resources/models/voicelock_pit_int8.onnx");
    let cam_path = PathBuf::from("resources/models/voicelock_campp_int8.onnx");
    assert!(sep_path.exists(), "missing bundled separator model at {}", sep_path.display());
    assert!(cam_path.exists(), "missing bundled CAM++ model at {}", cam_path.display());

    let mut backend = OnnxVoiceLockBackend::load(&sep_path, &cam_path)
        .expect("failed to load real ONNX models");

    // Load a real multi-speaker WAV mixture if present, otherwise synthesize a 2-tone test fixture.
    let audio: Vec<f32> = if let Some(wav_path) = find_sample_wav() {
        read_wav_f32(&wav_path)
    } else {
        (0..48_000)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.20 * (2.0 * std::f32::consts::PI * 520.0 * t).sin()
            })
            .collect()
    };
    assert!(audio.len() >= HOP_SAMPLES * 4, "test audio too short");

    // Verify CAM++ speaker embedding extraction produces unit-norm 512-d vector.
    let emb = backend
        .embed_speaker(&audio[..16_000.min(audio.len())])
        .expect("CAM++ embedding failed");
    assert_eq!(emb.len(), SPK_EMB_DIM);
    let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-3, "embedding not L2 normalized: {norm}");

    // Enroll one familiar voice in Voicebook and stream 5 hops (~1.6s) through StreamProcessor.
    let dir = tempdir().unwrap();
    let mut store = VoicebookStore::open(dir.path()).unwrap();
    let mom = store
        .create_voice("Mom".into(), false, emb, &audio[..16_000], 5.0, 0.92)
        .expect("failed to create voice");

    let sink = Arc::new(BufferAudioSink::new());
    let sink_dyn: Arc<dyn IsolatedAudioSink> = sink.clone();
    let mut proc = StreamProcessor::new(Box::new(backend), store, sink_dyn);
    proc.route.headphones_connected = true;

    let mut streamed_out = Vec::new();
    let max_hops = 5.min(audio.len() / HOP_SAMPLES);
    for h in 0..max_hops {
        let hop = &audio[h * HOP_SAMPLES..(h + 1) * HOP_SAMPLES];
        let out = proc.process_hop(hop);
        assert_eq!(out.len(), HOP_SAMPLES);
        assert!(out.iter().all(|x| x.is_finite()), "non-finite sample in streaming output");
        streamed_out.extend_from_slice(&out);
    }

    assert!(rms(&streamed_out) > 1e-4, "all-voices streaming output unexpectedly silent");
    assert!(proc.rtf > 0.0 && proc.latency_ms > 0.0, "RTF/latency telemetry not populated");
    assert_eq!(sink.snapshot().len(), max_hops, "IsolatedAudioSink did not receive every hop");

    // Verify selection state reflects enrolled voice and always displays familiar voice.
    proc.tracker.toggle_selection(&mom.id);
    let status = proc.snapshot_status();
    assert!(status.model_loaded);
    assert!(!status.all_voices_mode);
    assert!(status.room_voices.iter().any(|v| v.id == mom.id && v.selected));
    println!(
        "E2E ONNX verified: model={}, latency={:.1}ms, rtf={:.3}, voices={}",
        status.model_name,
        status.latency_ms,
        status.rtf,
        status.room_voices.len()
    );
}
