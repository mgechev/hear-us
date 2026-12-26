use std::fs;
use std::path::{Path, PathBuf};

use chrono::Utc;
use hound::{SampleFormat, WavSpec, WavWriter};
use thiserror::Error;
use uuid::Uuid;

use crate::audio::dsp::l2_normalize;
use crate::types::{MODEL_SAMPLE_RATE, SPK_EMB_DIM, VoiceProfile};

const AVATAR_PALETTE: &[&str] = &[
    "#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6", "#14B8A6", "#F97316",
];

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    #[error("Profile not found: {0}")]
    NotFound(String),
}

#[derive(Debug, Clone)]
pub struct StoredVoice {
    pub profile: VoiceProfile,
    pub embedding: Vec<f32>,
}

/// 100% offline local Voicebook persistence under `app_data_dir()/voicebook/`.
pub struct VoicebookStore {
    root: PathBuf,
    voices: Vec<StoredVoice>,
}

impl VoicebookStore {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, StorageError> {
        let root = root.as_ref().to_path_buf();
        for sub in ["embeddings", "prompts", "clips"] {
            fs::create_dir_all(root.join(sub))?;
        }
        let mut store = Self { root, voices: Vec::new() };
        store.load_all()?;
        Ok(store)
    }

    pub fn list_profiles(&self) -> Vec<VoiceProfile> {
        self.voices.iter().map(|v| v.profile.clone()).collect()
    }

    pub fn all_stored(&self) -> &[StoredVoice] {
        &self.voices
    }

    pub fn has_self_voice(&self) -> bool {
        self.voices.iter().any(|v| v.profile.is_self)
    }

    pub fn create_voice(
        &mut self,
        name: String,
        is_self: bool,
        mut embedding: Vec<f32>,
        audio_16k: &[f32],
        speech_sec: f32,
        quality_score: f32,
    ) -> Result<VoiceProfile, StorageError> {
        l2_normalize(&mut embedding);
        if is_self {
            self.clear_self_flags();
        }
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        let color = AVATAR_PALETTE[self.voices.len() % AVATAR_PALETTE.len()].to_string();
        let emb_rel = format!("embeddings/{id}.f32");
        let prompt_rel = format!("prompts/{id}.f32");
        let clip_rel = format!("clips/{id}.wav");

        write_f32_bin(&self.root.join(&emb_rel), &embedding)?;
        write_f32_bin(&self.root.join(&prompt_rel), &embedding)?;
        write_wav_16k(&self.root.join(&clip_rel), audio_16k)?;

        let profile = VoiceProfile {
            id,
            name: name.trim().to_string(),
            is_self,
            avatar_color: color,
            created_at: now.clone(),
            updated_at: now,
            enrolled_speech_sec: speech_sec,
            quality_score: quality_score.clamp(0.0, 1.0),
            embedding_path: emb_rel,
            prompt_bank_path: prompt_rel,
            enrollment_audio_path: clip_rel,
        };
        self.voices.push(StoredVoice { profile: profile.clone(), embedding });
        self.save_index()?;
        Ok(profile)
    }

    pub fn renew_voice(
        &mut self,
        id: &str,
        mut new_emb: Vec<f32>,
        audio_16k: &[f32],
        speech_sec: f32,
        quality_score: f32,
        append: bool,
    ) -> Result<VoiceProfile, StorageError> {
        l2_normalize(&mut new_emb);
        let idx = self
            .voices
            .iter()
            .position(|v| v.profile.id == id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;

        let (merged_emb, total_sec, merged_quality) = if append {
            let old = &self.voices[idx];
            let w_old = old.profile.enrolled_speech_sec.max(1.0);
            let w_new = speech_sec.max(1.0);
            let mut m: Vec<f32> = old
                .embedding
                .iter()
                .zip(new_emb.iter())
                .map(|(a, b)| a * w_old + b * w_new)
                .collect();
            l2_normalize(&mut m);
            let q = (old.profile.quality_score * w_old + quality_score * w_new) / (w_old + w_new);
            (m, old.profile.enrolled_speech_sec + speech_sec, q.clamp(0.0, 1.0))
        } else {
            (new_emb, speech_sec, quality_score.clamp(0.0, 1.0))
        };

        let profile = &mut self.voices[idx].profile;
        write_f32_bin(&self.root.join(&profile.embedding_path), &merged_emb)?;
        write_f32_bin(&self.root.join(&profile.prompt_bank_path), &merged_emb)?;
        write_wav_16k(&self.root.join(&profile.enrollment_audio_path), audio_16k)?;
        profile.enrolled_speech_sec = total_sec;
        profile.quality_score = merged_quality;
        profile.updated_at = Utc::now().to_rfc3339();
        self.voices[idx].embedding = merged_emb;

        let cloned = self.voices[idx].profile.clone();
        self.save_index()?;
        Ok(cloned)
    }

    pub fn rename_voice(&mut self, id: &str, new_name: String) -> Result<VoiceProfile, StorageError> {
        let entry = self
            .voices
            .iter_mut()
            .find(|v| v.profile.id == id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        entry.profile.name = new_name.trim().to_string();
        entry.profile.updated_at = Utc::now().to_rfc3339();
        let cloned = entry.profile.clone();
        self.save_index()?;
        Ok(cloned)
    }

    pub fn set_self_voice(&mut self, id: &str, is_self: bool) -> Result<VoiceProfile, StorageError> {
        if is_self {
            self.clear_self_flags();
        }
        let entry = self
            .voices
            .iter_mut()
            .find(|v| v.profile.id == id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        entry.profile.is_self = is_self;
        entry.profile.updated_at = Utc::now().to_rfc3339();
        let cloned = entry.profile.clone();
        self.save_index()?;
        Ok(cloned)
    }

    pub fn delete_voice(&mut self, id: &str) -> Result<(), StorageError> {
        let idx = self
            .voices
            .iter()
            .position(|v| v.profile.id == id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        let removed = self.voices.remove(idx);
        let _ = fs::remove_file(self.root.join(&removed.profile.embedding_path));
        let _ = fs::remove_file(self.root.join(&removed.profile.prompt_bank_path));
        let _ = fs::remove_file(self.root.join(&removed.profile.enrollment_audio_path));
        self.save_index()?;
        Ok(())
    }

    /// Load up to 2 seconds of enrollment clip for voice verification preview.
    pub fn load_preview_pcm(&self, id: &str) -> Result<Vec<f32>, StorageError> {
        let entry = self
            .voices
            .iter()
            .find(|v| v.profile.id == id)
            .ok_or_else(|| StorageError::NotFound(id.to_string()))?;
        let path = self.root.join(&entry.profile.enrollment_audio_path);
        let mut reader = hound::WavReader::open(path)?;
        let max_samples = (MODEL_SAMPLE_RATE as usize) * 2;
        let samples: Vec<f32> = reader
            .samples::<i16>()
            .take(max_samples)
            .filter_map(Result::ok)
            .map(|s| s as f32 / 32_768.0)
            .collect();
        Ok(samples)
    }

    fn clear_self_flags(&mut self) {
        for v in &mut self.voices {
            v.profile.is_self = false;
        }
    }

    fn load_all(&mut self) -> Result<(), StorageError> {
        let index_path = self.root.join("profiles.json");
        if !index_path.exists() {
            return Ok(());
        }
        let raw = fs::read_to_string(index_path)?;
        let profiles: Vec<VoiceProfile> = serde_json::from_str(&raw)?;
        for profile in profiles {
            let emb = read_f32_bin(&self.root.join(&profile.embedding_path))
                .unwrap_or_else(|_| vec![0.0_f32; SPK_EMB_DIM]);
            self.voices.push(StoredVoice { profile, embedding: emb });
        }
        Ok(())
    }

    fn save_index(&self) -> Result<(), StorageError> {
        let profiles: Vec<&VoiceProfile> = self.voices.iter().map(|v| &v.profile).collect();
        let json = serde_json::to_string_pretty(&profiles)?;
        fs::write(self.root.join("profiles.json"), json)?;
        Ok(())
    }
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<(), StorageError> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn read_f32_bin(path: &Path) -> Result<Vec<f32>, StorageError> {
    let bytes = fs::read(path)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn write_wav_16k(path: &Path, audio: &[f32]) -> Result<(), StorageError> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: MODEL_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &s in audio {
        let q = (s.clamp(-1.0, 1.0) * 32_767.0) as i16;
        writer.write_sample(q)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn voicebook_crud_and_renew_persist_across_reopen() {
        let dir = tempdir().unwrap();
        let mut store = VoicebookStore::open(dir.path()).unwrap();
        let emb1 = vec![1.0_f32; SPK_EMB_DIM];
        let wav = vec![0.1_f32; 8_000];
        let p = store.create_voice("Mom".into(), false, emb1, &wav, 6.0, 0.9).unwrap();
        assert_eq!(p.name, "Mom");

        let renamed = store.rename_voice(&p.id, "Mom (Elena)".into()).unwrap();
        assert_eq!(renamed.name, "Mom (Elena)");

        let self_p = store.set_self_voice(&p.id, true).unwrap();
        assert!(self_p.is_self);

        let renewed = store.renew_voice(&p.id, vec![0.5_f32; SPK_EMB_DIM], &wav, 4.0, 0.95, true).unwrap();
        assert!((renewed.enrolled_speech_sec - 10.0).abs() < 1e-4);

        let preview = store.load_preview_pcm(&p.id).unwrap();
        assert_eq!(preview.len(), 8_000);

        let reopened = VoicebookStore::open(dir.path()).unwrap();
        assert_eq!(reopened.list_profiles().len(), 1);
        assert_eq!(reopened.list_profiles()[0].name, "Mom (Elena)");

        store.delete_voice(&p.id).unwrap();
        assert!(store.list_profiles().is_empty());
    }
}
