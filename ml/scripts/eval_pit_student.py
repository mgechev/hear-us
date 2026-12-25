"""Evaluate VoiceLock-PIT-Student + WeSpeaker CAM++ with full intelligibility & streaming gates."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.augment import fit_or_crop, normalize_peak
from voicelock_ml.data.dataset import BenchmarkManifestDataset
from voicelock_ml.data.mixer import load_audio_mono
from voicelock_ml.eval.metrics import (
    check_intelligibility_gate,
    compute_estoi,
    compute_high_freq_ratio,
    compute_pesq,
    compute_rms_ratio,
    compute_sisdr_breakdown,
    compute_target_absent_suppression_db,
    compute_timing_f1,
    compute_word_error_rate,
)
from voicelock_ml.models.pit_student import PITStudentConfig, VoiceLockPITStudent
from voicelock_ml.models.speaker_encoder import PretrainedCAMPPlusEncoder
from voicelock_ml.streaming.ola import ChunkedOverlapAddEngine

OVERLAP_INERTIA_BIAS = 0.05
DIRECT_CONTINUITY_BONUS = 0.08
SIGN_FLIP_CORR_THRESH = 0.50


@dataclass
class _StreamTrackState:
    """Mutable per-utterance direct-window streaming continuity & mute debounce state."""

    prev_sel: np.ndarray | None
    prev_pos: float
    filled: int
    mute_streak: int


def _align_stems_to_previous(stems: np.ndarray, prev_stems: np.ndarray | None, hop_s: int, overlap: int) -> np.ndarray:
    """Align 2-stem permutation to previous window via signed overlap correlation with inertia."""
    if prev_stems is None:
        return stems
    pt = prev_stems[:, hop_s:]
    ch = stems[:, :overlap]
    n_p0, n_p1 = float(np.linalg.norm(pt[0])) + 1e-8, float(np.linalg.norm(pt[1])) + 1e-8
    n_c0, n_c1 = float(np.linalg.norm(ch[0])) + 1e-8, float(np.linalg.norm(ch[1])) + 1e-8
    same = float(np.dot(pt[0], ch[0])) / (n_p0 * n_c0) + float(np.dot(pt[1], ch[1])) / (n_p1 * n_c1)
    swap = float(np.dot(pt[0], ch[1])) / (n_p0 * n_c1) + float(np.dot(pt[1], ch[0])) / (n_p1 * n_c0)
    return stems[::-1].copy() if swap > same + OVERLAP_INERTIA_BIAS else stems


class VoiceLockPITSystem:
    """On-device VoiceLock system: VoiceLockPITStudent (2-stem denoiser) + WeSpeaker CAM++ selector."""

    def __init__(
        self,
        ckpt_path: Path,
        device: torch.device,
        absent_threshold: float = 0.16,
        neg_weight: float = 0.55,
    ) -> None:
        self.device = device
        self.absent_threshold = absent_threshold
        self.neg_weight = neg_weight
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config") or PITStudentConfig()
        self.sep = VoiceLockPITStudent(cfg).to(device).eval()
        self.sep.load_state_dict(ckpt["model"], strict=True)
        self.spk = PretrainedCAMPPlusEncoder().to(device).eval()

    @torch.no_grad()
    def embed(self, wav_1d: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(wav_1d.astype(np.float32)).unsqueeze(0).to(self.device)
        return self.spk.embed_frozen(t)

    @torch.no_grad()
    def embed_bank(self, enrolls: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, bool]:
        valid = [i for i, m in enumerate(mask) if float(m) > 0.5]
        if not valid:
            return torch.zeros((1, 512), device=self.device), False
        embs = [self.embed(enrolls[i]) for i in valid]
        return F.normalize(torch.cat(embs, dim=0).mean(dim=0, keepdim=True), p=2, dim=-1), True

    @torch.no_grad()
    def _select_from_stems(
        self,
        stems: np.ndarray,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        has_neg: bool,
    ) -> np.ndarray:
        best_idx, best_pos, best_rank = 0, -1e9, -1e9
        for i in range(stems.shape[0]):
            e = self.embed(stems[i])
            s_pos = float(F.cosine_similarity(e, pos_emb).item())
            s_neg = float(F.cosine_similarity(e, neg_emb).item()) if has_neg else 0.0
            rank = s_pos - self.neg_weight * s_neg
            if rank > best_rank:
                best_rank, best_pos, best_idx = rank, s_pos, i
        return stems[best_idx] if best_pos >= self.absent_threshold else np.zeros_like(stems[0])

    def _select_streaming_stem(
        self,
        stems: np.ndarray,
        state: _StreamTrackState,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        has_neg: bool,
        win_s: int,
        hop_s: int,
    ) -> np.ndarray:
        """Score current 1.6s window stems directly with CAM++ plus overlap continuity & sign lock."""
        overlap = win_s - hop_s
        state.filled = min(win_s, state.filled + hop_s)
        eval_slice = slice(win_s - state.filled, win_s)

        best_idx, best_pos, best_rank = 0, -1e9, -1e9
        for idx in range(2):
            e = self.embed(stems[idx, eval_slice])
            sp = float(F.cosine_similarity(e, pos_emb).item())
            sn = float(F.cosine_similarity(e, neg_emb).item()) if has_neg else 0.0
            rk = sp - self.neg_weight * sn
            if state.prev_sel is not None and state.prev_pos > 0.25:
                p_ov, c_ov = state.prev_sel[hop_s:], stems[idx, :overlap]
                corr = float(np.dot(p_ov, c_ov) / ((np.linalg.norm(p_ov) + 1e-8) * (np.linalg.norm(c_ov) + 1e-8)))
                rk += DIRECT_CONTINUITY_BONUS * corr
            if rk > best_rank:
                best_rank, best_pos, best_idx = rk, sp, idx

        sel = stems[best_idx].copy()
        if state.prev_sel is not None:
            p_ov, c_ov = state.prev_sel[hop_s:], sel[:overlap]
            dot_v = float(np.dot(p_ov, c_ov))
            denom = float((np.linalg.norm(p_ov) + 1e-8) * (np.linalg.norm(c_ov) + 1e-8))
            if dot_v < 0.0 and abs(dot_v) / denom > SIGN_FLIP_CORR_THRESH:
                sel = -sel

        state.prev_sel = sel
        state.prev_pos = best_pos
        stream_thresh = min(self.absent_threshold, 0.14)
        if state.filled >= win_s and best_pos < stream_thresh:
            state.mute_streak += 1
            if state.mute_streak >= 3:
                return np.zeros_like(sel)
        else:
            state.mute_streak = 0
        return sel

    @torch.no_grad()
    def extract(
        self,
        mixture: np.ndarray,
        pos_enrolls: np.ndarray,
        pos_mask: np.ndarray,
        neg_enrolls: np.ndarray | None = None,
        neg_mask: np.ndarray | None = None,
        streaming: bool = False,
    ) -> np.ndarray:
        pos_emb, has_pos = self.embed_bank(pos_enrolls, pos_mask)
        if not has_pos:
            return np.zeros_like(mixture, dtype=np.float32)
        has_neg = False
        neg_emb = torch.zeros_like(pos_emb)
        if neg_enrolls is not None and neg_mask is not None:
            neg_emb, has_neg = self.embed_bank(neg_enrolls, neg_mask)

        if not streaming:
            stems = self.sep(torch.from_numpy(mixture).unsqueeze(0).to(self.device)).squeeze(0).cpu().numpy()
            return self._select_from_stems(stems, pos_emb, neg_emb, has_neg)

        ola = ChunkedOverlapAddEngine()
        win_s, hop_s = ola.spec.window_samples, ola.spec.hop_samples
        state = _StreamTrackState(prev_sel=None, prev_pos=0.0, filled=0, mute_streak=0)

        def _proc(window: np.ndarray) -> np.ndarray:
            stems = self.sep(torch.from_numpy(window).unsqueeze(0).to(self.device)).squeeze(0).cpu().numpy()
            return self._select_streaming_stem(stems, state, pos_emb, neg_emb, has_neg, win_s, hop_s)

        return ola.process_stream(mixture, _proc)


def _transcribe_whisper(whisper, wav: np.ndarray, language: str) -> str:
    segs, _ = whisper.transcribe(wav.astype(np.float32), language=language, beam_size=3)
    return " ".join(s.text.strip() for s in segs).strip()


def _eval_manifest(
    sys_model: VoiceLockPITSystem,
    manifest_path: Path,
    use_neg: bool,
    streaming: bool,
    whisper=None,
    save_demo_dir: Path | None = None,
    limit: int | None = None,
    whisper_limit: int = 40,
) -> dict:
    ds = BenchmarkManifestDataset(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    gallery = raw.get("speaker_gallery", {}) if isinstance(raw, dict) else {}
    gal_embs = {
        sid: sys_model.embed(load_audio_mono(p, SAMPLE_RATE)[: 4 * SAMPLE_RATE]).squeeze(0)
        for sid, p in gallery.items()
    }
    if save_demo_dir:
        save_demo_dir.mkdir(parents=True, exist_ok=True)

    in_sdrs, out_sdrs, sisdris, pesqs, estois = [], [], [], [], []
    f1s, wers, spk_sims, absent_dbs, rms_ratios, hf_ratios = [], [], [], [], [], []
    id_ok, id_tot, wer_done = 0, 0, 0
    n_items = min(len(ds), limit) if limit else len(ds)

    for idx in range(n_items):
        it = ds[idx]
        mix, tgt = it["mixture"].numpy(), it["target"].numpy()
        est = sys_model.extract(
            mix,
            it["pos_enrolls"].numpy(),
            it["pos_mask"].numpy(),
            it["neg_enrolls"].numpy() if use_neg else None,
            it["neg_mask"].numpy() if use_neg else None,
            streaming=streaming,
        )
        if save_demo_dir and idx < 3 and float(it["target_present"].item()) > 0.5:
            sf.write(str(save_demo_dir / f"{it['id']}_before.wav"), mix, SAMPLE_RATE)
            sf.write(str(save_demo_dir / f"{it['id']}_after.wav"), est, SAMPLE_RATE)
            sf.write(str(save_demo_dir / f"{it['id']}_target.wav"), tgt, SAMPLE_RATE)

        if float(it["target_present"].item()) <= 0.5:
            absent_dbs.append(compute_target_absent_suppression_db(est, mix))
            continue

        in_db, out_db, imp_db = compute_sisdr_breakdown(est, tgt, mix)
        in_sdrs.append(in_db)
        out_sdrs.append(out_db)
        sisdris.append(imp_db)
        rms_ratios.append(compute_rms_ratio(est, tgt))
        hf_ratios.append(compute_high_freq_ratio(est, tgt, SAMPLE_RATE))

        p, e = compute_pesq(est, tgt, SAMPLE_RATE), compute_estoi(est, tgt, SAMPLE_RATE)
        if p is not None:
            pesqs.append(p)
        if e is not None:
            estois.append(e)
        f1s.append(compute_timing_f1(est, tgt))

        est_e, tgt_e = sys_model.embed(est), sys_model.embed(tgt)
        spk_sims.append(float(F.cosine_similarity(est_e, tgt_e).item()))
        if gal_embs and it["target_speaker_id"] in gal_embs:
            best_sid = max(
                gal_embs.items(),
                key=lambda kv: float(F.cosine_similarity(est_e, kv[1].unsqueeze(0)).item()),
            )[0]
            id_ok += int(best_sid == it["target_speaker_id"])
            id_tot += 1
        if whisper is not None and wer_done < whisper_limit:
            # Always transcribe the exact cropped target audio window so WER is never inflated by crop mismatch.
            ref_txt = _transcribe_whisper(whisper, tgt, it["language"])
            if ref_txt:
                hyp_txt = _transcribe_whisper(whisper, est, it["language"])
                wers.append(compute_word_error_rate(ref_txt, hyp_txt))
                wer_done += 1

    summary = {
        "manifest": manifest_path.name,
        "streaming": streaming,
        "use_neg_prompt": use_neg,
        "num_samples": n_items,
        "input_sisdr_db": round(float(np.mean(in_sdrs)), 3) if in_sdrs else 0.0,
        "output_sisdr_db": round(float(np.mean(out_sdrs)), 3) if out_sdrs else 0.0,
        "output_sisdr_median_db": round(float(np.median(out_sdrs)), 3) if out_sdrs else 0.0,
        "sisdri_db": round(float(np.mean(sisdris)), 3) if sisdris else 0.0,
        "sisdri_median_db": round(float(np.median(sisdris)), 3) if sisdris else 0.0,
        "pesq_wb": round(float(np.mean(pesqs)), 3) if pesqs else None,
        "estoi": round(float(np.mean(estois)), 4) if estois else None,
        "rms_ratio_mean": round(float(np.mean(rms_ratios)), 3) if rms_ratios else None,
        "rms_ratio_median": round(float(np.median(rms_ratios)), 3) if rms_ratios else None,
        "hf_energy_ratio": round(float(np.median(hf_ratios)), 3) if hf_ratios else None,
        "timing_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else None,
        "whisper_wer_pct": round(float(np.mean(wers)) * 100.0, 2) if wers else None,
        "top1_spk_id_pct": round(100.0 * id_ok / id_tot, 2) if id_tot else None,
        "absent_suppression_db": round(float(np.mean(absent_dbs)), 2) if absent_dbs else None,
    }
    summary["intelligibility_gate"] = check_intelligibility_gate(summary)
    return summary


def _eval_realtse(sys_model: VoiceLockPITSystem, realtse_root: Path, whisper, streaming: bool, limit_per_corpus: int = 30) -> dict:
    dev_dir = realtse_root / "REAL-T-dev"
    if not dev_dir.exists():
        return {"benchmark": "REAL-T-dev", "skipped": True}
    wav_index = {p.stem: p for p in dev_dir.rglob("*.wav")}
    rng = np.random.default_rng(0)
    ters, spk_sims = [], []
    seen: set[tuple[str, str]] = set()
    for corpus in ["AMI", "CHiME6", "DipCo"]:
        meta_csv = dev_dir / "DEV" / f"{corpus}_meta.csv"
        if not meta_csv.exists():
            continue
        count = 0
        with meta_csv.open("r", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                mix_stem, enr_stem, spk = row["mixture_utterance"].strip(), row["enrolment_speakers_utterance"].strip(), row["speaker"].strip()
                if (mix_stem, spk) in seen or mix_stem not in wav_index or enr_stem not in wav_index:
                    continue
                seen.add((mix_stem, spk))
                mix_wav = load_audio_mono(str(wav_index[mix_stem]), SAMPLE_RATE)
                enr_wav = normalize_peak(
                    fit_or_crop(load_audio_mono(str(wav_index[enr_stem]), SAMPLE_RATE), 4 * SAMPLE_RATE, rng), 0.9
                )
                est = sys_model.extract(mix_wav, enr_wav[None, :], np.ones(1, dtype=np.float32), streaming=streaming)
                spk_sims.append(float(F.cosine_similarity(sys_model.embed(est[: 8 * SAMPLE_RATE]), sys_model.embed(enr_wav)).item()))
                lang = row.get("language", "en").strip() or "en"
                hyp = _transcribe_whisper(whisper, est, lang)
                ters.append(compute_word_error_rate(row.get("ground_truth_transcript", ""), hyp))
                count += 1
                if count >= limit_per_corpus:
                    break
    return {
        "benchmark": "REAL-T-dev",
        "streaming": streaming,
        "num_samples": len(ters),
        "whisper_ter_pct": round(float(np.mean(ters)) * 100.0, 2) if ters else None,
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VoiceLock-PIT-Student with intelligibility gates.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--bench-dir", type=Path, default=Path("/workspace/data/benchmarks"))
    parser.add_argument("--realtse-root", type=Path, default=Path("/workspace/data/real_tse"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--whisper-limit", type=int, default=40)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys_model = VoiceLockPITSystem(args.ckpt, device)
    whisper = None
    if args.whisper_model and args.whisper_model.lower() != "none":
        from faster_whisper import WhisperModel

        dev = "cuda" if device.type == "cuda" else "cpu"
        whisper = WhisperModel(args.whisper_model, device=dev, compute_type="float16" if dev == "cuda" else "int8")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_specs = [
        ("realistic_en", "realistic_en_test.json", True, "samples/realistic_en"),
        ("realistic_bg", "realistic_bg_test.json", True, "samples/realistic_bg"),
        ("libri2mix_noisy", "libri2mix_noisy_test.json", True, "samples/libri2mix"),
        ("whamr", "whamr_test.json", True, "samples/whamr"),
        ("noisy_pos_only", "noisy_pos_neg_test.json", False, None),
        ("noisy_pos_neg", "noisy_pos_neg_test.json", True, None),
        ("bg_cocktail", "bg_cocktail_test.json", True, "samples/bg_cocktail"),
    ]
    results = {}
    for key, fname, use_neg, demo_sub in eval_specs:
        mpath = args.bench_dir / fname
        if not mpath.exists():
            continue
        results[key] = _eval_manifest(
            sys_model, mpath, use_neg, args.streaming, whisper,
            args.out_dir / demo_sub if demo_sub else None,
            args.limit, args.whisper_limit,
        )
    if whisper is not None:
        results["realtse_dev"] = _eval_realtse(sys_model, args.realtse_root, whisper, args.streaming, limit_per_corpus=30)

    print(json.dumps(results, indent=2), flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
