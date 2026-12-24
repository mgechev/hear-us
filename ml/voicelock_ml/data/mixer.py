"""Dynamic on-the-fly multi-speaker mixture & Pos/Neg enrollment curriculum generator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from voicelock_ml.config import DEFAULT_ENROLL_SEC, DEFAULT_MIX_SEC, SAMPLE_RATE
from voicelock_ml.data.augment import (
    apply_gain_and_soft_clip,
    apply_mic_eq_coloration,
    convolve_rir,
    fit_or_crop,
    mix_at_snr,
    normalize_peak,
    rms,
)
from voicelock_ml.data.manifest import Utterance, group_by_speaker

AudioLoader = Callable[[str, int], np.ndarray]


def load_audio_mono(path: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load mono float32 waveform resampled to sample_rate."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if sr != sample_rate:
        gcd = int(np.gcd(sr, sample_rate))
        mono = resample_poly(mono, sample_rate // gcd, sr // gcd).astype(np.float32)
    return mono


@dataclass(frozen=True)
class CurriculumStageConfig:
    """Sampling probabilities controlling Stage 1 (clean) vs Stage 2 (real-world chaos)."""

    stage: int = 2
    mix_sec: float = DEFAULT_MIX_SEC
    enroll_sec: float = DEFAULT_ENROLL_SEC
    max_pos_targets: int = 3
    max_neg_prompts: int = 2
    num_candidates: int = 6
    lang_weights: tuple[tuple[str, float], ...] = (("en", 0.60), ("bg", 0.30), ("bilingual", 0.10))
    target_k_probs: tuple[float, ...] = (0.15, 0.55, 0.20, 0.10)  # k in {0, 1, 2, 3}
    min_interferers: int = 1
    max_interferers: int = 3
    noise_prob: float = 0.85
    rir_prob: float = 0.70
    noisy_enroll_prob: float = 0.50
    neg_prompt_prob: float = 0.55
    mic_eq_prob: float = 0.40
    snr_db_range: tuple[float, float] = (-5.0, 15.0)
    sir_db_range: tuple[float, float] = (-5.0, 5.0)


def stage1_config() -> CurriculumStageConfig:
    """Stage 1: Clean high-overlap 2-speaker foundation (k=1, 1 interferer, no noise/RIR)."""
    return CurriculumStageConfig(
        stage=1,
        target_k_probs=(0.0, 1.0, 0.0, 0.0),
        min_interferers=1,
        max_interferers=1,
        noise_prob=0.0,
        rir_prob=0.0,
        noisy_enroll_prob=0.0,
        neg_prompt_prob=0.0,
        mic_eq_prob=0.0,
    )


def stage2_config() -> CurriculumStageConfig:
    """Stage 2: Noisy + reverberant + Pos/Neg enrollment + k in {0..3} multi-target."""
    return CurriculumStageConfig(
        stage=2,
        target_k_probs=(0.12, 0.63, 0.20, 0.05),
        min_interferers=1,
        max_interferers=2,
        noise_prob=0.80,
        rir_prob=0.60,
        noisy_enroll_prob=0.45,
        neg_prompt_prob=0.55,
        mic_eq_prob=0.0,  # Avoid unaligned IIR phase shift against phase-sensitive SNR target
        snr_db_range=(-2.0, 15.0),
    )


class DynamicMixtureGenerator:
    """Generates speaker-balanced mixtures with Pos/Neg prompts and Presence labels."""

    def __init__(
        self,
        utterances: list[Utterance],
        noise_paths: list[str] | None = None,
        rir_paths: list[str] | None = None,
        config: CurriculumStageConfig | None = None,
        loader: AudioLoader = load_audio_mono,
    ) -> None:
        self._cfg = config or stage2_config()
        self._loader = loader
        self._noise_paths = list(noise_paths or [])
        self._rir_paths = list(rir_paths or [])
        self._by_speaker = group_by_speaker(utterances)
        self._eligible = {k: v for k, v in self._by_speaker.items() if len(v) >= 2}
        if len(self._eligible) < 4:
            raise ValueError(f"Need >=4 speakers with >=2 utterances; got {len(self._eligible)}")
        self._speakers_by_lang = self._index_speakers_by_lang()
        self._all_speakers = sorted(self._eligible.keys())

    def _index_speakers_by_lang(self) -> dict[str, list[str]]:
        by_lang: dict[str, list[str]] = {}
        for spk, utts in self._eligible.items():
            lang = utts[0].language.lower()
            by_lang.setdefault(lang, []).append(spk)
        return {k: sorted(v) for k, v in by_lang.items()}

    def _choose_speakers(self, count: int, rng: np.random.Generator) -> list[str]:
        langs = [item[0] for item in self._cfg.lang_weights]
        probs = np.array([item[1] for item in self._cfg.lang_weights], dtype=np.float64)
        probs = probs / probs.sum()
        mode = str(rng.choice(langs, p=probs))

        if mode != "bilingual" and len(self._speakers_by_lang.get(mode, [])) >= count:
            pool = self._speakers_by_lang[mode]
            idx = rng.choice(len(pool), size=count, replace=False)
            return [pool[int(i)] for i in idx]

        pool = self._all_speakers
        idx = rng.choice(len(pool), size=min(count, len(pool)), replace=False)
        return [pool[int(i)] for i in idx]

    def _sample_pair(self, speaker: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        utts = self._eligible[speaker]
        idx = rng.choice(len(utts), size=2, replace=False)
        mix_wav = self._loader(utts[int(idx[0])].audio_path, SAMPLE_RATE)
        enroll_wav = self._loader(utts[int(idx[1])].audio_path, SAMPLE_RATE)
        return mix_wav, enroll_wav

    def _maybe_load_random(self, paths: list[str], rng: np.random.Generator) -> np.ndarray | None:
        if not paths:
            return None
        for _ in range(4):
            path = paths[int(rng.integers(0, len(paths)))]
            try:
                wav = self._loader(path, SAMPLE_RATE)
                if wav.size > 0 and np.isfinite(wav).all():
                    return wav
            except (RuntimeError, OSError, ValueError):
                continue
        return None

    def _prepare_track(
        self, raw: np.ndarray, mix_len: int, rng: np.random.Generator, use_rir: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        aligned = fit_or_crop(raw, mix_len, rng)
        if not use_rir:
            return aligned, aligned
        rir = self._maybe_load_random(self._rir_paths, rng)
        if rir is None:
            return aligned, aligned
        return convolve_rir(aligned, rir)

    def _scale_pair_to_sir(
        self, rev: np.ndarray, early: np.ndarray, ref_rms: float, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply ONE shared SIR gain to both reverberant and early-target tracks so amplitudes match."""
        cur = rms(rev)
        if cur < 1e-7:
            return rev, early
        sir_db = float(rng.uniform(*self._cfg.sir_db_range))
        gain = (ref_rms * (10.0 ** (sir_db / 20.0))) / cur
        return (rev * gain).astype(np.float32), (early * gain).astype(np.float32)

    def _build_enrollment(
        self,
        clean_enroll: np.ndarray,
        interferer_enroll: np.ndarray | None,
        rng: np.random.Generator,
    ) -> np.ndarray:
        enroll_len = round(self._cfg.enroll_sec * SAMPLE_RATE)
        wav = fit_or_crop(clean_enroll, enroll_len, rng)
        if rng.random() >= self._cfg.noisy_enroll_prob:
            return normalize_peak(wav, peak=0.9)
        if interferer_enroll is not None and rng.random() < 0.6:
            intf = fit_or_crop(interferer_enroll, enroll_len, rng)
            wav, _ = mix_at_snr(wav, intf, float(rng.uniform(0.0, 10.0)))
        noise = self._maybe_load_random(self._noise_paths, rng)
        if noise is not None:
            wav, _ = mix_at_snr(wav, fit_or_crop(noise, enroll_len, rng), float(rng.uniform(0.0, 15.0)))
        return normalize_peak(wav, peak=0.9)

    def _accumulate_speakers(
        self,
        pos_spks: list[str],
        intf_spks: list[str],
        k_targets: int,
        use_rir: bool,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray | set[str]]:
        cfg = self._cfg
        mix_len = round(cfg.mix_sec * SAMPLE_RATE)
        enroll_len = round(cfg.enroll_sec * SAMPLE_RATE)
        ref_rms = 0.12

        mix_buf = np.zeros(mix_len, dtype=np.float32)
        target_buf = np.zeros(mix_len, dtype=np.float32)
        residual_buf = np.zeros(mix_len, dtype=np.float32)
        pos_enrolls = np.zeros((cfg.max_pos_targets, enroll_len), dtype=np.float32)
        pos_mask = np.zeros(cfg.max_pos_targets, dtype=np.float32)
        neg_enrolls = np.zeros((cfg.max_neg_prompts, enroll_len), dtype=np.float32)
        neg_mask = np.zeros(cfg.max_neg_prompts, dtype=np.float32)

        intf_pool: list[np.ndarray] = []
        active: set[str] = set()
        for spk in intf_spks:
            raw_m, raw_e = self._sample_pair(spk, rng)
            intf_pool.append(raw_e)
            rev, early = self._prepare_track(raw_m, mix_len, rng, use_rir)
            rev_s, early_s = self._scale_pair_to_sir(rev, early, ref_rms, rng)
            mix_buf += rev_s
            residual_buf += early_s
            active.add(spk)

        for idx, spk in enumerate(pos_spks[: cfg.max_pos_targets]):
            raw_m, raw_e = self._sample_pair(spk, rng)
            pos_enrolls[idx] = self._build_enrollment(raw_e, intf_pool[0] if intf_pool else None, rng)
            pos_mask[idx] = 1.0
            if k_targets > 0:
                rev, early = self._prepare_track(raw_m, mix_len, rng, use_rir)
                rev_s, early_s = self._scale_pair_to_sir(rev, early, ref_rms, rng)
                mix_buf += rev_s
                target_buf += early_s
                active.add(spk)

        if intf_pool and rng.random() < cfg.neg_prompt_prob:
            for idx in range(min(len(intf_pool), cfg.max_neg_prompts)):
                neg_enrolls[idx] = normalize_peak(fit_or_crop(intf_pool[idx], enroll_len, rng), 0.9)
                neg_mask[idx] = 1.0

        return {
            "mixture": mix_buf,
            "target": target_buf,
            "residual": residual_buf,
            "pos_enrolls": pos_enrolls,
            "pos_mask": pos_mask,
            "neg_enrolls": neg_enrolls,
            "neg_mask": neg_mask,
            "active": active,
        }

    def _apply_environment(
        self,
        mix_buf: np.ndarray,
        target_buf: np.ndarray,
        residual_buf: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self._cfg
        mix_len = len(mix_buf)
        if self._noise_paths and rng.random() < cfg.noise_prob:
            noise = self._maybe_load_random(self._noise_paths, rng)
            if noise is not None:
                mix_buf, _ = mix_at_snr(
                    mix_buf, fit_or_crop(noise, mix_len, rng), float(rng.uniform(*cfg.snr_db_range))
                )
        if rng.random() < cfg.mic_eq_prob:
            mix_buf = apply_mic_eq_coloration(mix_buf, rng)
        if cfg.stage >= 2:
            gain = 10.0 ** (rng.uniform(-6.0, 3.0) / 20.0)
            mix_buf = (mix_buf * gain).astype(np.float32)
            target_buf = (target_buf * gain).astype(np.float32)
            residual_buf = (residual_buf * gain).astype(np.float32)

        peak = max(float(np.max(np.abs(mix_buf))), float(np.max(np.abs(target_buf))), 1e-6)
        scale = 0.9 / peak if peak > 0.9 else 1.0
        return (
            (mix_buf * scale).astype(np.float32),
            (target_buf * scale).astype(np.float32),
            (residual_buf * scale).astype(np.float32),
        )

    def sample(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Sample a single training/validation mixture dictionary with prompts & labels."""
        cfg = self._cfg
        enroll_len = round(cfg.enroll_sec * SAMPLE_RATE)

        k_probs = np.array(cfg.target_k_probs, dtype=np.float64)
        k_targets = int(rng.choice(len(k_probs), p=k_probs / k_probs.sum()))
        hi_intf = min(cfg.max_interferers, 2) if k_targets >= 2 else cfg.max_interferers
        n_intf = int(rng.integers(cfg.min_interferers, max(cfg.min_interferers, hi_intf) + 1))
        total_spks = max(1, k_targets) + n_intf

        chosen = self._choose_speakers(total_spks, rng)
        pos_spks = chosen[: max(1, k_targets)]
        intf_spks = chosen[max(1, k_targets) : max(1, k_targets) + n_intf]
        use_rir = bool(self._rir_paths) and (rng.random() < cfg.rir_prob)

        acc = self._accumulate_speakers(pos_spks, intf_spks, k_targets, use_rir, rng)
        mix_buf, target_buf, residual_buf = self._apply_environment(
            acc["mixture"], acc["target"], acc["residual"], rng  # type: ignore[arg-type]
        )
        cand_enrolls, cand_labels = self._build_presence_candidates(
            acc["active"], enroll_len, rng  # type: ignore[arg-type]
        )
        return {
            "mixture": mix_buf,
            "target": target_buf,
            "residual": residual_buf,
            "pos_enrolls": acc["pos_enrolls"],  # type: ignore[dict-item]
            "pos_mask": acc["pos_mask"],  # type: ignore[dict-item]
            "neg_enrolls": acc["neg_enrolls"],  # type: ignore[dict-item]
            "neg_mask": acc["neg_mask"],  # type: ignore[dict-item]
            "cand_enrolls": cand_enrolls,
            "cand_labels": cand_labels,
            "target_present": np.array(1.0 if k_targets > 0 else 0.0, dtype=np.float32),
        }

    def _build_presence_candidates(
        self, active_speakers: set[str], enroll_len: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        n_cand = self._cfg.num_candidates
        cands = np.zeros((n_cand, enroll_len), dtype=np.float32)
        labels = np.zeros(n_cand, dtype=np.float32)

        active_list = sorted(active_speakers)
        inactive_pool = [s for s in self._all_speakers if s not in active_speakers]
        rng.shuffle(active_list)
        n_act = min(len(active_list), max(1, n_cand // 2))
        selected = [(s, 1.0) for s in active_list[:n_act]]
        n_inact = min(len(inactive_pool), n_cand - len(selected))
        if n_inact > 0:
            idxs = rng.choice(len(inactive_pool), size=n_inact, replace=False)
            selected.extend((inactive_pool[int(i)], 0.0) for i in idxs)
        rng.shuffle(selected)

        for idx, (spk, label) in enumerate(selected[:n_cand]):
            utts = self._eligible[spk]
            raw = self._loader(utts[int(rng.integers(0, len(utts)))].audio_path, SAMPLE_RATE)
            cands[idx] = normalize_peak(fit_or_crop(raw, enroll_len, rng), 0.9)
            labels[idx] = label
        return cands, labels
