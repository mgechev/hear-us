use std::collections::{HashMap, HashSet};

use crate::audio::dsp::{cosine_similarity, l2_normalize, rms};
use crate::storage::voicebook::StoredVoice;
use crate::types::{MODEL_SAMPLE_RATE, RoomVoice, VoiceLiveState};

const GUEST_COLORS: &[&str] = &["#38BDF8", "#A78BFA", "#34D399", "#FBBF24", "#FB7185", "#2DD4BF"];
const SPEECH_RMS_THRESHOLD: f32 = 0.005;
const GUEST_CREATE_RMS_THRESHOLD: f32 = 0.015; // Require clear speech (not faint room/bleed noise) to create a Guest
const BLEED_STEM_RATIO: f32 = 0.25;            // Ignore secondary stem < -12 dB below dominant stem for Guest creation
const FAMILIAR_MATCH_THRESHOLD: f32 = 0.36;
const SELF_MUTE_THRESHOLD: f32 = 0.24;         // Fast, reliable self-voice detection on 640 ms close-mic windows
const SELF_MIX_MUTE_THRESHOLD: f32 = 0.30;     // Raw-mix dominance check catches close-mic self speech even if PIT splits it
const SELF_BLEED_MUTE_THRESHOLD: f32 = 0.18;   // Also silence secondary reverb/bleed stem when user is talking
const OTHER_SPEAKER_OVERRIDE_SIM: f32 = 0.34;  // Strong match for another speaker overrides secondary bleed suppression
const GUEST_MERGE_THRESHOLD: f32 = 0.34;       // Real reverberant rooms yield 0.34–0.50 on 1s CAM++ windows
const GUEST_CONSOLIDATE_THRESHOLD: f32 = 0.40; // Auto-merge duplicate guests whose centroids converge
const GUEST_CONFIRM_HITS: u32 = 2;             // Require 2 consistent speech hits before showing a new Guest card
const PENDING_EXPIRE_MS: u64 = 10_000;
const GUEST_IDLE_PRUNE_MS: u64 = 90_000;
const MAX_ACTIVE_GUESTS: usize = 4;
const EMA_ALPHA: f32 = 0.42;
const TARGET_STREAM_THRESHOLD: f32 = 0.18;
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

#[derive(Debug, Clone)]
struct PendingGuest {
    centroid: Vec<f32>,
    hits: u32,
    audio_16k: Vec<f32>,
    speech_sec: f32,
    last_heard_ms: u64,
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
    pending_guests: Vec<PendingGuest>,
    next_guest_num: u32,
    selected_ids: HashSet<String>,
    prev_pos_score: f32,
    absent_hops: u8,
    self_tail_hops: u8,
}

impl SpeakerTracker {
    pub fn new() -> Self {
        Self {
            familiar_presence: HashMap::new(),
            guests: Vec::new(),
            pending_guests: Vec::new(),
            next_guest_num: 1,
            selected_ids: HashSet::new(),
            prev_pos_score: 0.0,
            absent_hops: ABSENT_DEBOUNCE_HOPS,
            self_tail_hops: 0,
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
        self.pending_guests.clear();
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
    /// embeddings, optional raw-mix embedding (for instant self-voice cancellation), and overlap
    /// continuity cosines against the previously selected output.
    pub fn update_hop(
        &mut self,
        stems_hop: &[&[f32]; 2],
        stem_embs: &[Option<&[f32]>; 2],
        mix_emb: Option<&[f32]>,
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
        let mut stem_other_sim = [0.0_f32; 2];

        let stem_rms = [rms(stems_hop[0]), rms(stems_hop[1])];
        let dominant_rms = stem_rms[0].max(stem_rms[1]);
        let mut self_sims = [0.0_f32; 2];

        for s in 0..2 {
            let energy = stem_rms[s];
            if energy < SPEECH_RMS_THRESHOLD {
                continue;
            }
            let Some(emb) = stem_embs[s] else {
                continue;
            };
            self_sims[s] = best_self_similarity(emb, familiar);
            stem_other_sim[s] = self.best_non_self_similarity(emb, familiar);

            if let Some((fam_id, fam_name, is_self, sim)) = best_familiar_match(emb, familiar) {
                active_ids_this_hop.insert(fam_id.clone());
                active_labels.push(fam_name);
                stem_matched_ids[s] = Some(fam_id.clone());
                stem_is_self[s] =
                    is_self || (mute_self && self_sims[s] >= SELF_MUTE_THRESHOLD && self_sims[s] >= sim - 0.04);
                let st = self.familiar_presence.entry(fam_id).or_default();
                update_presence(st, sim, energy, true, now_ms);
            } else if mute_self && self_sims[s] >= SELF_MUTE_THRESHOLD && self_sims[s] >= stem_other_sim[s] - 0.04 {
                // Close-mic proximity effect can reduce self cosine below 0.36; still cancel self cleanly!
                stem_is_self[s] = true;
                if let Some(self_voice) = familiar.iter().find(|v| v.profile.is_self) {
                    active_ids_this_hop.insert(self_voice.profile.id.clone());
                    active_labels.push(self_voice.profile.name.clone());
                    stem_matched_ids[s] = Some(self_voice.profile.id.clone());
                    let st = self.familiar_presence.entry(self_voice.profile.id.clone()).or_default();
                    update_presence(st, self_sims[s], energy, true, now_ms);
                }
            } else {
                // Only allow a clear, non-bleed stem to create/promote a brand-new Guest.
                let is_residual_bleed =
                    dominant_rms > GUEST_CREATE_RMS_THRESHOLD && energy < dominant_rms * BLEED_STEM_RATIO;
                let allow_create = energy >= GUEST_CREATE_RMS_THRESHOLD && !is_residual_bleed;
                if let Some((guest_id, guest_name)) =
                    self.match_or_promote_guest(emb, stems_hop[s], hop_sec, energy, now_ms, allow_create)
                {
                    active_ids_this_hop.insert(guest_id.clone());
                    active_labels.push(guest_name);
                    stem_matched_ids[s] = Some(guest_id);
                }
            }
        }

        // Raw-mix dominance self-check: catches close-mic user speech immediately even if
        // PIT-Pro splits a loud close-mic voice strangely across both stems.
        let mix_self_sim = mix_emb
            .map(|m| best_self_similarity(m, familiar))
            .unwrap_or(0.0);
        if mute_self && mix_self_sim >= SELF_MIX_MUTE_THRESHOLD {
            for s in 0..2 {
                if stem_other_sim[s] < OTHER_SPEAKER_OVERRIDE_SIM {
                    stem_is_self[s] = true;
                }
            }
        }

        // If user is talking right into the iPhone mic, PIT-Pro can leak room reverb / self-echo
        // into the other stem — suppress that secondary bleed stem unless another real speaker owns it.
        if mute_self && (stem_is_self[0] ^ stem_is_self[1]) {
            let self_s = if stem_is_self[0] { 0 } else { 1 };
            let other_s = 1 - self_s;
            let other_is_selected = stem_matched_ids[other_s]
                .as_ref()
                .map(|id| self.selected_ids.contains(id))
                .unwrap_or(false);
            if !other_is_selected
                && stem_other_sim[other_s] < OTHER_SPEAKER_OVERRIDE_SIM
                && (self_sims[other_s] >= SELF_BLEED_MUTE_THRESHOLD
                    || stem_rms[other_s] < stem_rms[self_s] * 0.50)
            {
                stem_is_self[other_s] = true;
            }
        }

        // Brief 1-hop reverb-tail guard right after the wearer finishes speaking so room echo
        // of the wearer's last syllable doesn't bounce back into headphones.
        if mute_self && (stem_is_self[0] || stem_is_self[1]) {
            self.self_tail_hops = 1;
        } else if mute_self && self.self_tail_hops > 0 {
            self.self_tail_hops -= 1;
            for s in 0..2 {
                if stem_other_sim[s] < OTHER_SPEAKER_OVERRIDE_SIM && self_sims[s] >= SELF_BLEED_MUTE_THRESHOLD {
                    stem_is_self[s] = true;
                }
            }
        }

        self.prune_stale(now_ms);
        self.consolidate_duplicate_guests();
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

    fn match_or_promote_guest(
        &mut self,
        emb: &[f32],
        hop_pcm: &[f32],
        hop_sec: f32,
        energy: f32,
        now_ms: u64,
        allow_create: bool,
    ) -> Option<(String, String)> {
        // 1. Try matching an existing confirmed Guest.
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
            let alpha = 0.22_f32;
            for (c, &e) in g.centroid.iter_mut().zip(emb.iter()) {
                *c = (1.0 - alpha) * *c + alpha * e;
            }
            l2_normalize(&mut g.centroid);
            g.sample_count += 1;
            g.speech_sec += hop_sec;
            append_capped(&mut g.audio_16k, hop_pcm, MAX_GUEST_AUDIO_SAMPLES);
            update_presence(&mut g.presence, best_sim, energy, true, now_ms);
            return Some((g.id.clone(), g.name.clone()));
        }

        if !allow_create {
            return None;
        }

        // 2. Match or create a pending candidate; only promote once consistently heard.
        let mut pend_idx = None;
        let mut pend_sim = GUEST_MERGE_THRESHOLD;
        for (idx, p) in self.pending_guests.iter().enumerate() {
            let sim = cosine_similarity(emb, &p.centroid);
            if sim > pend_sim {
                pend_sim = sim;
                pend_idx = Some(idx);
            }
        }

        if let Some(idx) = pend_idx {
            let p = &mut self.pending_guests[idx];
            let alpha = 0.35_f32;
            for (c, &e) in p.centroid.iter_mut().zip(emb.iter()) {
                *c = (1.0 - alpha) * *c + alpha * e;
            }
            l2_normalize(&mut p.centroid);
            p.hits += 1;
            p.speech_sec += hop_sec;
            p.last_heard_ms = now_ms;
            append_capped(&mut p.audio_16k, hop_pcm, MAX_GUEST_AUDIO_SAMPLES);

            if p.hits < GUEST_CONFIRM_HITS {
                return None;
            }
            let promoted = self.pending_guests.remove(idx);
            return Some(self.promote_confirmed_guest(promoted, energy, now_ms));
        }

        let mut centroid = emb.to_vec();
        l2_normalize(&mut centroid);
        let mut audio_16k = Vec::new();
        append_capped(&mut audio_16k, hop_pcm, MAX_GUEST_AUDIO_SAMPLES);
        self.pending_guests.push(PendingGuest {
            centroid,
            hits: 1,
            audio_16k,
            speech_sec: hop_sec,
            last_heard_ms: now_ms,
        });
        if self.pending_guests.len() > 8 {
            self.pending_guests.remove(0);
        }
        None
    }

    fn promote_confirmed_guest(
        &mut self,
        cand: PendingGuest,
        energy: f32,
        now_ms: u64,
    ) -> (String, String) {
        // Respect room cap: if full, merge into closest guest or replace oldest unselected quiet guest.
        if self.guests.len() >= MAX_ACTIVE_GUESTS {
            if let Some((idx, _)) = self
                .guests
                .iter()
                .enumerate()
                .map(|(i, g)| (i, cosine_similarity(&cand.centroid, &g.centroid)))
                .filter(|(_, sim)| *sim >= 0.22)
                .max_by(|a, b| a.1.total_cmp(&b.1))
            {
                let g = &mut self.guests[idx];
                g.speech_sec += cand.speech_sec;
                append_capped(&mut g.audio_16k, &cand.audio_16k, MAX_GUEST_AUDIO_SAMPLES);
                update_presence(&mut g.presence, 0.75, energy, true, now_ms);
                return (g.id.clone(), g.name.clone());
            }
            if let Some(evict_idx) = self
                .guests
                .iter()
                .enumerate()
                .filter(|(_, g)| !self.selected_ids.contains(&g.id))
                .min_by_key(|(_, g)| g.presence.last_heard_ms)
                .map(|(i, _)| i)
            {
                self.guests.remove(evict_idx);
            }
        }

        let num = self.next_guest_num;
        self.next_guest_num += 1;
        let id = format!("guest-{num}");
        let name = format!("Guest {num}");
        let color = GUEST_COLORS[(num as usize - 1) % GUEST_COLORS.len()].to_string();
        let mut presence = PresenceState::default();
        update_presence(&mut presence, 0.85, energy, true, now_ms);
        presence.speaking = true;
        presence.ever_heard = true;

        self.guests.push(GuestCluster {
            id: id.clone(),
            name: name.clone(),
            color,
            centroid: cand.centroid,
            sample_count: cand.hits,
            audio_16k: cand.audio_16k,
            speech_sec: cand.speech_sec,
            presence,
        });
        (id, name)
    }

    fn prune_stale(&mut self, now_ms: u64) {
        self.pending_guests
            .retain(|p| now_ms.saturating_sub(p.last_heard_ms) <= PENDING_EXPIRE_MS);
        self.guests.retain(|g| {
            self.selected_ids.contains(&g.id)
                || now_ms.saturating_sub(g.presence.last_heard_ms) <= GUEST_IDLE_PRUNE_MS
        });
    }

    fn consolidate_duplicate_guests(&mut self) {
        let mut i = 0;
        while i < self.guests.len() {
            let mut j = i + 1;
            while j < self.guests.len() {
                if cosine_similarity(&self.guests[i].centroid, &self.guests[j].centroid)
                    >= GUEST_CONSOLIDATE_THRESHOLD
                {
                    let dup = self.guests.remove(j);
                    if self.selected_ids.remove(&dup.id) {
                        self.selected_ids.insert(self.guests[i].id.clone());
                    }
                    let keep = &mut self.guests[i];
                    for (c, &e) in keep.centroid.iter_mut().zip(dup.centroid.iter()) {
                        *c = 0.7 * *c + 0.3 * e;
                    }
                    l2_normalize(&mut keep.centroid);
                    keep.sample_count += dup.sample_count;
                    keep.speech_sec += dup.speech_sec;
                    keep.presence.last_heard_ms =
                        keep.presence.last_heard_ms.max(dup.presence.last_heard_ms);
                    keep.presence.speaking |= dup.presence.speaking;
                    append_capped(&mut keep.audio_16k, &dup.audio_16k, MAX_GUEST_AUDIO_SAMPLES);
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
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
        // Only hold debounce when the active stem is NOT clearly another unselected speaker.
        let clearly_unselected =
            neg_scores[best_s] > pos_scores[best_s] + 0.05 || rank_scores[best_s] < 0.0;

        if self.selected_ids.len() == 1 {
            if pos_scores[best_s] >= TARGET_STREAM_THRESHOLD
                && pos_scores[best_s] >= neg_scores[best_s] - 0.04
                && rank_scores[best_s] >= 0.05
            {
                self.absent_hops = 0;
                gains[best_s] = 1.0;
                // When a single selected speaker is split across both PIT stems, keep the
                // second stem too so volume never pumps up/down between hops.
                if pos_scores[other_s] >= SPLIT_SPEAKER_SECOND_STEM_POS
                    && pos_scores[other_s] > neg_scores[other_s] + SPLIT_SPEAKER_MARGIN
                {
                    gains[other_s] = 1.0;
                }
            } else if !clearly_unselected
                && self.absent_hops < ABSENT_DEBOUNCE_HOPS
                && rank_scores[best_s].is_finite()
            {
                self.absent_hops += 1;
                gains[best_s] = 1.0;
            } else {
                self.absent_hops = ABSENT_DEBOUNCE_HOPS;
            }
        } else {
            let mut any_hit = false;
            for s in 0..2 {
                if pos_scores[s] >= TARGET_STREAM_THRESHOLD
                    && pos_scores[s] >= neg_scores[s] - 0.04
                    && rank_scores[s] >= 0.08
                {
                    gains[s] = 1.0;
                    any_hit = true;
                }
            }
            if any_hit {
                self.absent_hops = 0;
            } else if !clearly_unselected
                && self.absent_hops < ABSENT_DEBOUNCE_HOPS
                && rank_scores[best_s].is_finite()
            {
                self.absent_hops += 1;
                gains[best_s] = 1.0;
            } else {
                self.absent_hops = ABSENT_DEBOUNCE_HOPS;
            }
        }

        self.prev_pos_score = best_pos;
        (gains, best_pos)
    }

    fn best_non_self_similarity(&self, emb: &[f32], familiar: &[StoredVoice]) -> f32 {
        let fam_max = familiar
            .iter()
            .filter(|v| !v.profile.is_self)
            .map(|v| cosine_similarity(emb, &v.embedding))
            .fold(0.0_f32, f32::max);
        let guest_max = self
            .guests
            .iter()
            .map(|g| cosine_similarity(emb, &g.centroid))
            .fold(0.0_f32, f32::max);
        fam_max.max(guest_max)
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

fn best_self_similarity(emb: &[f32], familiar: &[StoredVoice]) -> f32 {
    familiar
        .iter()
        .filter(|v| v.profile.is_self)
        .map(|v| cosine_similarity(emb, &v.embedding))
        .fold(0.0_f32, f32::max)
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

        // Single brief noise/bleed hit does NOT spawn a phantom guest.
        let bleed = vec![0.01_f32; 5_120];
        let noise_emb = make_emb(42);
        tracker.update_hop(&[&loud, &bleed], &[Some(&guest_emb), Some(&noise_emb)], None, [0.0, 0.0], &familiar, false, 320);
        assert_eq!(tracker.build_room_voices(&familiar).len(), 2, "single unconfirmed hit should not create guest");

        // Second consistent speech hit promotes Guest 1 cleanly (and still ignores bleed stem).
        tracker.update_hop(&[&loud, &bleed], &[Some(&guest_emb), Some(&noise_emb)], None, [0.0, 0.0], &familiar, false, 640);
        let voices = tracker.build_room_voices(&familiar);
        assert_eq!(voices.len(), 3);
        assert!(voices.iter().any(|v| v.name == "Guest 1" && v.is_guest));

        // Select Mom only -> unselected Guest 1 is IMMEDIATELY muted on hop 1 (zero bleed!).
        tracker.toggle_selection("mom");
        let dec = tracker.update_hop(
            &[&loud, &quiet],
            &[Some(&guest_emb), None],
            None,
            [0.0, 0.0],
            &familiar,
            true,
            960,
        );
        assert_eq!(dec.stem_gains, [0.0, 0.0], "unselected speaker must be muted immediately");

        // All Voices mode with mute_self=true -> self voice is muted while Mom plays through.
        tracker.select_all();
        let mom_emb = make_emb(0);
        let self_emb = make_emb(1);
        let dec_all = tracker.update_hop(
            &[&loud, &loud],
            &[Some(&mom_emb), Some(&self_emb)],
            None,
            [0.0, 0.0],
            &familiar,
            true,
            1280,
        );
        assert_eq!(dec_all.stem_gains, [1.0, 0.0], "self voice must be muted in All Voices mode");
    }
}
