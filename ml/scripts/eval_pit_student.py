"""Evaluate VoiceLock-PIT-Student + frozen VoxCeleb2 WeSpeaker CAM++ across all 5 benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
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
    compute_estoi,
    compute_pesq,
    compute_sisdr_improvement,
    compute_target_absent_suppression_db,
    compute_timing_f1,
    compute_word_error_rate,
)
from voicelock_ml.models.pit_student import PITStudentConfig, VoiceLockPITStudent
from voicelock_ml.models.speaker_encoder import PretrainedCAMPPlusEncoder
from voicelock_ml.streaming.ola import ChunkedOverlapAddEngine


class VoiceLockPITSystem:
    """On-device VoiceLock system: VoiceLockPITStudent (2-stem denoiser) + WeSpeaker CAM++ selector."""

    def __init__(
        self,
        ckpt_path: Path,
        device: torch.device,
        absent_threshold: float = 0.24,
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
        best_idx = 0
        best_pos = -1e9
        best_rank = -1e9
        for i in range(stems.shape[0]):
            e = self.embed(stems[i])
            s_pos = float(F.cosine_similarity(e, pos_emb).item())
            s_neg = float(F.cosine_similarity(e, neg_emb).item()) if has_neg else 0.0
            rank = s_pos - self.neg_weight * s_neg
            if rank > best_rank:
                best_rank = rank
                best_pos = s_pos
                best_idx = i
        return stems[best_idx] if best_pos >= self.absent_threshold else np.zeros_like(stems[0])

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
        win_s = ola.spec.window_samples
        hop_s = ola.spec.hop_samples
        overlap = win_s - hop_s
        buf_len = 3 * SAMPLE_RATE
        state = {
            "prev_stems": None,
            "ring_stems": np.zeros((2, buf_len), dtype=np.float32),
            "filled": 0,
        }

        def _proc(window: np.ndarray) -> np.ndarray:
            stems = self.sep(torch.from_numpy(window).unsqueeze(0).to(self.device)).squeeze(0).cpu().numpy()
            # Align permutation to previous chunk via scale-normalized dot product on active overlap region
            if state["prev_stems"] is not None:
                pt = state["prev_stems"][:, hop_s:]
                ch = stems[:, :overlap]
                n_p0, n_p1 = float(np.linalg.norm(pt[0])) + 1e-8, float(np.linalg.norm(pt[1])) + 1e-8
                n_c0, n_c1 = float(np.linalg.norm(ch[0])) + 1e-8, float(np.linalg.norm(ch[1])) + 1e-8
                same = float(np.dot(pt[0], ch[0])) / (n_p0 * n_c0) + float(np.dot(pt[1], ch[1])) / (n_p1 * n_c1)
                swap = float(np.dot(pt[0], ch[1])) / (n_p0 * n_c1) + float(np.dot(pt[1], ch[0])) / (n_p1 * n_c0)
                if swap > same:
                    stems = stems[::-1].copy()
            state["prev_stems"] = stems

            # Append newly separated hop into rolling 3s clean-stream buffers for accurate CAM++ ID
            end_i = win_s - ola.spec.lookahead_samples
            hop_slice = stems[:, end_i - hop_s : end_i]
            state["ring_stems"] = np.roll(state["ring_stems"], -hop_s, axis=1)
            state["ring_stems"][:, -hop_s:] = hop_slice
            state["filled"] = min(buf_len, state["filled"] + hop_s)

            # Use full rolling clean audio (>= 1.28s once filled) for CAM++ scoring!
            eval_len = max(state["filled"], hop_s)
            best_idx, best_pos, best_rank = 0, -1e9, -1e9
            for idx in range(2):
                seg = state["ring_stems"][idx, -eval_len:] if state["filled"] >= 2 * hop_s else stems[idx]
                e = self.embed(seg)
                sp = float(F.cosine_similarity(e, pos_emb).item())
                sn = float(F.cosine_similarity(e, neg_emb).item()) if has_neg else 0.0
                rank = sp - self.neg_weight * sn
                if rank > best_rank:
                    best_rank, best_pos, best_idx = rank, sp, idx
            # Only apply target-absent mute once >= 0.96s of real audio has entered the buffer
            stream_thresh = min(self.absent_threshold, 0.16)
            if state["filled"] >= 3 * hop_s and best_pos < stream_thresh:
                return np.zeros_like(stems[0])
            return stems[best_idx]

        return ola.process_stream(mixture, _proc)


def _eval_manifest(
    sys_model: VoiceLockPITSystem,
    manifest_path: Path,
    use_neg: bool,
    streaming: bool,
    whisper=None,
    save_demo_dir: Path | None = None,
    limit: int | None = None,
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

    sisdris, pesqs, estois, f1s, wers, spk_sims, absent_dbs = [], [], [], [], [], [], []
    id_ok, id_tot = 0, 0
    n_items = min(len(ds), limit) if limit else len(ds)

    for idx in range(n_items):
        it = ds[idx]
        mix = it["mixture"].numpy()
        tgt = it["target"].numpy()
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

        if float(it["target_present"].item()) > 0.5:
            sisdris.append(compute_sisdr_improvement(est, tgt, mix))
            p = compute_pesq(est, tgt, SAMPLE_RATE)
            e = compute_estoi(est, tgt, SAMPLE_RATE)
            if p is not None:
                pesqs.append(p)
            if e is not None:
                estois.append(e)
            f1s.append(compute_timing_f1(est, tgt))
            est_e = sys_model.embed(est)
            tgt_e = sys_model.embed(tgt)
            spk_sims.append(float(F.cosine_similarity(est_e, tgt_e).item()))
            if gal_embs and it["target_speaker_id"] in gal_embs:
                best_sid = max(
                    gal_embs.items(),
                    key=lambda kv: float(F.cosine_similarity(est_e, kv[1].unsqueeze(0)).item()),
                )[0]
                id_ok += int(best_sid == it["target_speaker_id"])
                id_tot += 1
            if whisper is not None and it["transcript"]:
                segs, _ = whisper.transcribe(est.astype(np.float32), language=it["language"], beam_size=3)
                hyp = " ".join(s.text.strip() for s in segs).strip()
                wers.append(compute_word_error_rate(it["transcript"], hyp))
        else:
            absent_dbs.append(compute_target_absent_suppression_db(est, mix))

    return {
        "manifest": manifest_path.name,
        "streaming": streaming,
        "use_neg_prompt": use_neg,
        "num_samples": n_items,
        "sisdri_db": round(float(np.mean(sisdris)), 3) if sisdris else 0.0,
        "sisdri_median_db": round(float(np.median(sisdris)), 3) if sisdris else 0.0,
        "pesq_wb": round(float(np.mean(pesqs)), 3) if pesqs else None,
        "estoi": round(float(np.mean(estois)), 4) if estois else None,
        "timing_f1": round(float(np.mean(f1s)), 4) if f1s else None,
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else None,
        "whisper_wer_pct": round(float(np.mean(wers)) * 100.0, 2) if wers else None,
        "top1_spk_id_pct": round(100.0 * id_ok / id_tot, 2) if id_tot else None,
        "absent_suppression_db": round(float(np.mean(absent_dbs)), 2) if absent_dbs else None,
    }


def _eval_realtse(sys_model: VoiceLockPITSystem, realtse_root: Path, whisper, streaming: bool, limit_per_corpus: int = 30) -> dict:
    dev_dir = realtse_root / "REAL-T-dev"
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
                mix_stem = row["mixture_utterance"].strip()
                enr_stem = row["enrolment_speakers_utterance"].strip()
                spk = row["speaker"].strip()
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
                segs, _ = whisper.transcribe(est.astype(np.float32), language=lang, beam_size=3)
                hyp = " ".join(s.text.strip() for s in segs).strip()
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
    parser = argparse.ArgumentParser(description="Evaluate VoiceLock-PIT-Student + CAM++ across all 5 benchmarks.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--bench-dir", type=Path, default=Path("/workspace/data/benchmarks"))
    parser.add_argument("--realtse-root", type=Path, default=Path("/workspace/data/real_tse"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--whisper-model", default="small")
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
    results = {
        "libri2mix_noisy": _eval_manifest(
            sys_model, args.bench_dir / "libri2mix_noisy_test.json", True, args.streaming, None, args.out_dir / "samples/libri2mix", args.limit
        ),
        "whamr": _eval_manifest(
            sys_model, args.bench_dir / "whamr_test.json", True, args.streaming, None, args.out_dir / "samples/whamr", args.limit
        ),
        "noisy_pos_only": _eval_manifest(
            sys_model, args.bench_dir / "noisy_pos_neg_test.json", False, args.streaming, None, None, args.limit
        ),
        "noisy_pos_neg": _eval_manifest(
            sys_model, args.bench_dir / "noisy_pos_neg_test.json", True, args.streaming, None, None, args.limit
        ),
        "bg_cocktail": _eval_manifest(
            sys_model, args.bench_dir / "bg_cocktail_test.json", True, args.streaming, whisper, args.out_dir / "samples/bg_cocktail", args.limit
        ),
    }
    if whisper is not None:
        results["realtse_dev"] = _eval_realtse(sys_model, args.realtse_root, whisper, args.streaming, limit_per_corpus=30)

    print(json.dumps(results, indent=2), flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
