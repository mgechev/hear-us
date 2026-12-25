use std::sync::Mutex;

use crate::types::ChunkMeta;

/// Non-blocking extension seam for future live per-speaker EN+BG transcription
/// (e.g., `whisper.cpp` or `BuzzASR` in v2) receiving clean, speaker-attributed 16 kHz PCM.
pub trait IsolatedAudioSink: Send + Sync {
    fn on_isolated_chunk(&self, pcm_16k: &[f32], meta: &ChunkMeta);

    fn sink_name(&self) -> &'static str {
        "custom"
    }
}

/// Default v1 zero-overhead no-op sink.
#[derive(Debug, Default)]
pub struct NoopAudioSink;

impl IsolatedAudioSink for NoopAudioSink {
    #[inline]
    fn on_isolated_chunk(&self, _pcm_16k: &[f32], _meta: &ChunkMeta) {}

    fn sink_name(&self) -> &'static str {
        "noop"
    }
}

/// Thread-safe recording sink useful for verification and future ASR bridge prototyping.
#[derive(Debug, Default)]
pub struct BufferAudioSink {
    chunks: Mutex<Vec<(Vec<f32>, ChunkMeta)>>,
}

impl BufferAudioSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> Vec<(Vec<f32>, ChunkMeta)> {
        self.chunks.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl IsolatedAudioSink for BufferAudioSink {
    fn on_isolated_chunk(&self, pcm_16k: &[f32], meta: &ChunkMeta) {
        if let Ok(mut guard) = self.chunks.lock() {
            guard.push((pcm_16k.to_vec(), meta.clone()));
        }
    }

    fn sink_name(&self) -> &'static str {
        "buffer"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_sink_records_isolated_chunks_and_metadata() {
        let sink = BufferAudioSink::new();
        let meta = ChunkMeta {
            selected_speaker_ids: vec!["mom-1".into()],
            active_speaker_labels: vec!["Mom".into()],
            timestamp_ms: 1_280,
            sample_rate: 16_000,
        };
        sink.on_isolated_chunk(&[0.1, -0.2, 0.3], &meta);
        let captured = sink.snapshot();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].0.len(), 3);
        assert_eq!(captured[0].1.active_speaker_labels, vec!["Mom"]);
    }
}
