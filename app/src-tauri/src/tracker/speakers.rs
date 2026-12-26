use std::collections::{HashMap, HashSet};

use crate::audio::dsp::{cosine_similarity, l2_normalize, rms};
use crate::storage::voicebook::StoredVoice;
use crate::types::{MODEL_SAMPLE_RATE, RoomVoice, VoiceLiveState};

const GUEST_COLORS: &[&str] = &["#38BDF8", "#A78BFA", "#34D399", "#FBBF24", "#FB7185", "#2DD4BF"];
const SPEECH_RMS_THRESHOLD: f32 = 0.005;
const FAMILIAR_MATCH_THRESHOLD: f32 = 0.40;
const GUEST_MERGE_THRESHOLD: f32 = 0.44;
const EMA_ALPHA: f32 = 0.42;
const TARGET_STREAM_THRESHOLD: f32 = 0.14;
const SPLIT_SPEAKER_SECOND_STEM_POS: f32 = 0.25;
const SPLIT_SPEAKER_MARGIN: f32 = 0.10;
const CONTINUITY_PREV_POS_GATE: f32 = 0.25;
const CONTINUITY_BONUS_WEIGHT: f32 = 0.08;
const ABSENT_DEBOUNCE_HOPS: u8 = 5;
const ONSET_CHUNKS: u8 = 2;
const RELEASE_CHUNKS: u8 = 3;
const MAX_GUEST_AUDIO_SAMPLES: usize = (MODEL_SAMPLE_RATE as usize) * 12;

#[derive(Debug, Clone)]
struct PresenceState {
    ema_score: f32,
    onset_count: u8,
    release_count: u8,
    speaking: bool,
    ever_heard: bool,
    last_heard_ms: u64,
    energy: f32,
}

impl Default for PresenceState {
    fn default() -> Self {
        Self {
            ema_score: 0.0,
            onset_count: 0,
            release_count: 0,
            speaking: false,
            ever_heard: false,
            last_heard_ms: 0,
            energy: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct GuestCluster {
    id: String,
    name: String,
    color: String,
    centroid: Vec<f32>,
    sample_count: u32,
    audio_16k: Vec<f32>,
    speech_sec: f32,
    presence: PresenceState,
}

/// Output of one streaming hop: which stems to route to headphones and active labels.
#[derive(Debug, Clone)]
pub struct RoutingDecision {
    pub stem_gains: [f32; 2],
    pub best_pos_score: f32,
    pub active_labels: Vec<String>,
}

/// Online familiar-voice presence tracker, guest clusterer, and direct-window Pos−Neg stem router.
pub struct SpeakerTracker {
    familiar_presence: HashMap<String, PresenceState>,
    guests: Vec<GuestCluster>,
    next_guest_num: u32,
    selected_ids: HashSet<String>,
    prev_pos_score: f32,
    absent_hops: u8,
}

impl SpeakerTracker {
    pub fn new() -> Self {
        Self {
            familiar_presence: HashMap::new(),
            guests: Vec::new(),
            next_guest_num: 1,
            selected_ids: HashSet::new(),
            prev_pos_score: 0.0,
            absent_hops: ABSENT_DEBOUNCE_HOPS,
        }
    }

    pub fn toggle_selection(&mut self, id: &str) {
        if !self.selected_ids.remove(id) {
            self.selected_ids.insert(id.to_string());
        }
    }

    pub fn select_all(&mut self) {
        self.selected_ids.clear();
    }

    pub fn selected_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.selected_ids.iter().cloned().collect();
        ids.sort();
        ids
    }

    pub fn is_all_voices_mode(&self) -> bool {
        self.selected_ids.is_empty()
    }

    pub fn clear_guests(&mut self) {
        for g in &self.guests {
            self.selected_ids.remove(&g.id);
        }
        self.guests.clear();
        self.next_guest_num = 1;
    }

    pub fn remove_familiar_id(&mut self, id: &str) {
        self.familiar_presence.remove(id);
        self.selected_ids.remove(id);
    }

    /// Extract a heard guest's centroid, accumulated clean audio, and duration for saving.
    pub fn take_guest_for_save(&mut self, guest_id: &str) -> Option<(Vec<f32>, Vec<f32>, f32)> {
        let idx = self.guests.iter().position(|g| g.id == guest_id)?;
        let g = self.guests.remove(idx);
        let was_selected = self.selected_ids.remove(guest_id);
        let _ = was_selected;
        Some((g.centroid, g.audio_16k, g.speech_sec.max(1.0)))
    }

    /// Update tracker for one `320 ms` hop given `[stem0_hop, stem1_hop]`, direct-window CAM++
    /// embeddings, and overlap continuity cosines against the previously selected output.
    pub fn update_hop(
        &mut self,
        stems_hop: &[&[f32]; 2],
        stem_embs: &[Option<&[f32]>; 2],
        continuity_cos: [f32; 2],
        familiar: &[StoredVoice],
        mute_self: bool,
        now_ms: u64,
    ) -> RoutingDecision {
        let hop_sec = stems_hop[0].len() as f32 / MODEL_SAMPLE_RATE as f32;
        let mut active_ids_this_hop: HashSet<String> = HashSet::new();
        let mut active_labels = Vec::new();
        let mut stem_matched_ids: [Option<String>; 2] = [None, None];
        let mut stem_is_self = [false, false];

        for s in 0..2 {
            let energy = rms(stems_hop[s]);
            if energy < SPEECH_RMS_THRESHOLD {
                continue;
            }
            let Some(emb) = stem_embs[s] else {
                continue;
            };
            if let Some((fam_id, fam_name, is_self, sim)) = best_familiar_match(emb, familiar) {
                active_ids_this_hop.insert(fam_id.clone());
                active_labels.push(fam_name);
                stem_matched_ids[s] = Some(fam_id.clone());
                stem_is_self[s] = is_self;
                let st = self.familiar_presence.entry(fam_id).or_default();
                update_presence(st, sim, energy, true, now_ms);
            } else {
                let (guest_id, guest_name) = self.match_or_create_guest(emb, stems_hop[s], hop_sec, energy, now_ms);
                active_ids_this_hop.insert(guest_id.clone());
                active_labels.push(guest_name);
                stem_matched_ids[s] = Some(guest_id);
            }
        }

        self.decay_inactive_voices(familiar, &active_ids_this_hop, now_ms);
        let (stem_gains, best_pos_score) = self.compute_stem_gains(
            stems_hop,
            stem_embs,
            &stem_matched_ids,
            stem_is_self,
            continuity_cos,
            familiar,
            mute_self,
        );
        RoutingDecision {
            stem_gains,
            best_pos_score,
            active_labels,
        }
    }

    /// Build the ordered RoomVoice list for Screen 2 (`Listen`):
    /// Always includes ALL saved familiar voices + all heard Session Guests.
    pub fn build_room_voices(&self, familiar: &[StoredVoice]) -> Vec<RoomVoice> {
        let mut voices = Vec::with_capacity(familiar.len() + self.guests.len());
        for fam in familiar {
            let st = self.familiar_presence.get(&fam.profile.id);
            let live_state = match st {
                Some(p) if p.speaking => VoiceLiveState::Speaking,
                Some(p) if p.ever_heard => VoiceLiveState::Quiet,
                _ => VoiceLiveState::ListeningFor,
            };
            voices.push(RoomVoice {
                id: fam.profile.id.clone(),
                name: fam.profile.name.clone(),
                is_guest: false,
                is_self: fam.profile.is_self,
                avatar_color: fam.profile.avatar_color.clone(),
                state: live_state,
                energy: st.map(|p| p.energy).unwrap_or(0.0),
                selected: self.selected_ids.contains(&fam.profile.id),
                last_heard_ms: st.map(|p| p.last_heard_ms).unwrap_or(0),
                speech_sec: fam.profile.enrolled_speech_sec,
            });
        }
        for g in &self.guests {
            let live_state = if g.presence.speaking {
                VoiceLiveState::Speaking
            } else {
                VoiceLiveState::Quiet
            };
            voices.push(RoomVoice {
                id: g.id.clone(),
                name: g.name.clone(),
                is_guest: true,
                is_self: false,
                avatar_color: g.color.clone(),
                state: live_state,
                energy: g.presence.energy,
                selected: self.selected_ids.contains(&g.id),
                last_heard_ms: g.presence.last_heard_ms,
                speech_sec: g.speech_sec,
            });
        }
        voices.sort_by(|a, b| {
            let rank = |v: &RoomVoice| -> u8 {
                if v.state == VoiceLiveState::Speaking || v.selected {
                    0
                } else if v.state == VoiceLiveState::Quiet {
                    1
                } else {
                    2
                }
            };
            rank(a).cmp(&rank(b)).then_with(|| a.name.cmp(&b.name))
        });
        voices
    }

    fn match_or_create_guest(
        &mut self,
        emb: &[f32],
        hop_pcm: &[f32],
        hop_sec: f32,
        energy: f32,
        now_ms: u64,
    ) -> (String, String) {
        let mut best_idx = None;
        let mut best_sim = GUEST_MERGE_THRESHOLD;
        for (idx, g) in self.guests.iter().enumerate() {
            let sim = cosine_similarity(emb, &g.centroid);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            let g = &mut self.guests[idx];
            let alpha = 0.25_f32;
            for (c, &e) in g.centroid.iter_mut().zip(emb.iter()) {
                *c = (1.0 - alpha) * *c + alpha * e;
            }
            l2_normalize(&mut g.centroid);
            g.sample_count += 1;
            g.speech_sec += hop_sec;
            append_capped(&mut g.audio_16k, hop_pcm, MAX_GUEST_AUDIO_SAMPLES);
            update_presence(&mut g.presence, best_sim, energy, true, now_ms);
            return (g.id.clone(), g.name.clone());
        }

        let num = self.next_guest_num;
        self.next_guest_num += 1;
        let id = format!("guest-{num}");
        let name = format!("Guest {num}");
        let color = GUEST_COLORS[(num as usize - 1) % GUEST_COLORS.len()].to_string();
        let mut centroid = emb.to_vec();
        l2_normalize(&mut centroid);
        let mut presence = PresenceState::default();
        update_presence(&mut presence, 0.85, energy, true, now_ms);
        presence.speaking = true;
        presence.ever_heard = true;

        let mut audio_16k = Vec::new();
        append_capped(&mut audio_16k, hop_pcm, MAX_GUEST_AUDIO_SAMPLES);
        self.guests.push(GuestCluster {
            id: id.clone(),
            name: name.clone(),
            color,
            centroid,
            sample_count: 1,
            audio_16k,
            speech_sec: hop_sec,
            presence,
        });
        (id, name)
    }

    fn decay_inactive_voices(&mut self, familiar: &[StoredVoice], active: &HashSet<String>, now_ms: u64) {
        for fam in familiar {
            if !active.contains(&fam.profile.id) {
                if let Some(st) = self.familiar_presence.get_mut(&fam.profile.id) {
                    update_presence(st, 0.0, 0.0, false, now_ms);
                }
            }
        }
        for g in &mut self.guests {
            if !active.contains(&g.id) {
                update_presence(&mut g.presence, 0.0, 0.0, false, now_ms);
            }
        }
    }

    fn compute_stem_gains(
        &mut self,
        stems_hop: &[&[f32]; 2],
        stem_embs: &[Option<&[f32]>; 2],
        matched_ids: &[Option<String>; 2],
        stem_is_self: [bool; 2],
        continuity_cos: [f32; 2],
        familiar: &[StoredVoice],
        mute_self: bool,
    ) -> ([f32; 2], f32) {
        let mut gains = [0.0_f32; 2];
        if self.selected_ids.is_empty() {
            for s in 0..2 {
                if !(mute_self && stem_is_self[s]) {
                    gains[s] = 1.0;
                }
            }
            self.prev_pos_score = 1.0;
            self.absent_hops = 0;
            return (gains, 1.0);
        }

        let mut pos_scores = [-1.0_f32; 2];
        let mut neg_scores = [0.0_f32; 2];
        let mut rank_scores = [f32::NEG_INFINITY; 2];
        let use_continuity = self.prev_pos_score > CONTINUITY_PREV_POS_GATE;

        for s in 0..2 {
            if rms(stems_hop[s]) < SPEECH_RMS_THRESHOLD * 0.5 || (mute_self && stem_is_self[s]) {
                continue;
            }
            let (s_pos, s_neg) =
                self.pos_neg_pair(stem_embs[s], matched_ids[s].as_deref(), familiar, mute_self);
            pos_scores[s] = s_pos;
            neg_scores[s] = s_neg;
            let cont_bonus = if use_continuity {
                CONTINUITY_BONUS_WEIGHT * continuity_cos[s].abs()
            } else {
                0.0
            };
            rank_scores[s] = s_pos - 0.55 * s_neg + cont_bonus;
        }

        let best_s = if rank_scores[0] >= rank_scores[1] { 0 } else { 1 };
        let other_s = 1 - best_s;
        let best_pos = pos_scores[best_s].max(0.0);

        if self.selected_ids.len() == 1 {
            if pos_scores[best_s] >= TARGET_STREAM_THRESHOLD {
                self.absent_hops = 0;
                gains[best_s] = 1.0;
                // When a single selected speaker is split across both PIT stems, keep the
                // second stem too so volume never pumps up/down between hops.
                if pos_scores[other_s] >= SPLIT_SPEAKER_SECOND_STEM_POS
                    && pos_scores[other_s] > neg_scores[other_s] + SPLIT_SPEAKER_MARGIN
                {
                    gains[other_s] = 1.0;
                }
            } else if self.absent_hops < ABSENT_DEBOUNCE_HOPS && rank_scores[best_s].is_finite() {
                self.absent_hops += 1;
                gains[best_s] = 1.0;
            } else {
                self.absent_hops = ABSENT_DEBOUNCE_HOPS;
            }
        } else {
            let mut any_hit = false;
            for s in 0..2 {
                if pos_scores[s] >= TARGET_STREAM_THRESHOLD && rank_scores[s] >= 0.08 {
                    gains[s] = 1.0;
                    any_hit = true;
                }
            }
            if any_hit {
                self.absent_hops = 0;
            } else if self.absent_hops < ABSENT_DEBOUNCE_HOPS && rank_scores[best_s].is_finite() {
                self.absent_hops += 1;
                gains[best_s] = 1.0;
            } else {
                self.absent_hops = ABSENT_DEBOUNCE_HOPS;
            }
        }

        self.prev_pos_score = best_pos;
        (gains, best_pos)
    }

    fn pos_neg_pair(
        &self,
        emb: Option<&[f32]>,
        matched_id: Option<&str>,
        familiar: &[StoredVoice],
        mute_self: bool,
    ) -> (f32, f32) {
        let Some(emb) = emb else {
            let p = matched_id
                .map(|id| if self.selected_ids.contains(id) { 0.6 } else { 0.0 })
                .unwrap_or(0.0);
            return (p, 0.0);
        };
        let mut best_pos = 0.0_f32;
        let mut best_neg = 0.0_f32;

        for fam in familiar {
            let sim = cosine_similarity(emb, &fam.embedding);
            let is_selected =
                self.selected_ids.contains(&fam.profile.id) && !(mute_self && fam.profile.is_self);
            if is_selected {
                best_pos = best_pos.max(sim);
            } else {
                best_neg = best_neg.max(sim);
            }
        }
        for g in &self.guests {
            let sim = cosine_similarity(emb, &g.centroid);
            if self.selected_ids.contains(&g.id) {
                best_pos = best_pos.max(sim);
            } else {
                best_neg = best_neg.max(sim);
            }
        }
        (best_pos, best_neg)
    }
}

impl Default for SpeakerTracker {
    fn default() -> Self {
        Self::new()
    }
}

fn best_familiar_match(emb: &[f32], familiar: &[StoredVoice]) -> Option<(String, String, bool, f32)> {
    let mut best: Option<(String, String, bool, f32)> = None;
    for fam in familiar {
        let sim = cosine_similarity(emb, &fam.embedding);
        if sim >= FAMILIAR_MATCH_THRESHOLD && best.as_ref().map(|b| sim > b.3).unwrap_or(true) {
            best = Some((fam.profile.id.clone(), fam.profile.name.clone(), fam.profile.is_self, sim));
        }
    }
    best
}

fn update_presence(st: &mut PresenceState, sim: f32, energy: f32, hit: bool, now_ms: u64) {
    st.ema_score = EMA_ALPHA * sim + (1.0 - EMA_ALPHA) * st.ema_score;
    st.energy = 0.5 * energy + 0.5 * st.energy;
    if hit {
        st.ever_heard = true;
        st.last_heard_ms = now_ms;
        st.release_count = 0;
        st.onset_count = st.onset_count.saturating_add(1);
        if st.onset_count >= ONSET_CHUNKS {
            st.speaking = true;
        }
    } else {
        st.onset_count = 0;
        st.release_count = st.release_count.saturating_add(1);
        if st.release_count >= RELEASE_CHUNKS {
            st.speaking = false;
            st.energy = 0.0;
        }
    }
}

fn append_capped(dst: &mut Vec<f32>, src: &[f32], cap: usize) {
    if dst.len() >= cap {
        return;
    }
    let take = (cap - dst.len()).min(src.len());
    dst.extend_from_slice(&src[..take]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{SPK_EMB_DIM, VoiceProfile};

    fn make_emb(seed: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; SPK_EMB_DIM];
        v[seed % SPK_EMB_DIM] = 1.0;
        v
    }

    fn make_voice(id: &str, name: &str, is_self: bool, seed: usize) -> StoredVoice {
        StoredVoice {
            profile: VoiceProfile {
                id: id.into(),
                name: name.into(),
                is_self,
                avatar_color: "#4F46E5".into(),
                created_at: String::new(),
                updated_at: String::new(),
                enrolled_speech_sec: 12.0,
                quality_score: 0.9,
                embedding_path: String::new(),
                prompt_bank_path: String::new(),
                enrollment_audio_path: String::new(),
            },
            embedding: make_emb(seed),
        }
    }

    #[test]
    fn tracker_lists_unheard_familiar_voices_and_clusters_guests() {
        let mut tracker = SpeakerTracker::new();
        let familiar = vec![make_voice("mom", "Mom", false, 0), make_voice("me", "Me", true, 1)];
        let loud = vec![0.1_f32; 5_120];
        let quiet = vec![0.0_f32; 5_120];
        let guest_emb = make_emb(9);

        // Before anyone speaks, both familiar voices appear as ListeningFor.
        let initial = tracker.build_room_voices(&familiar);
        assert_eq!(initial.len(), 2);
        assert!(initial.iter().all(|v| v.state == VoiceLiveState::ListeningFor));

        // Unknown voice speaks -> creates Guest 1 persistently.
        tracker.update_hop(&[&loud, &quiet], &[Some(&guest_emb), None], [0.0, 0.0], &familiar, false, 320);
        let voices = tracker.build_room_voices(&familiar);
        assert_eq!(voices.len(), 3);
        assert!(voices.iter().any(|v| v.name == "Guest 1" && v.is_guest));

        // Select Mom only -> after 5-hop absent debounce, Guest 1 stem is muted (k=0 silence).
        tracker.toggle_selection("mom");
        let mut dec = tracker.update_hop(&[&loud, &quiet], &[Some(&guest_emb), None], [0.0, 0.0], &familiar, false, 640);
        for step in 1..=5 {
            dec = tracker.update_hop(
                &[&loud, &quiet],
                &[Some(&guest_emb), None],
                [0.0, 0.0],
                &familiar,
                false,
                640 + step * 320,
            );
        }
        assert_eq!(dec.stem_gains, [0.0, 0.0]);
    }
}
