"""Evaluate open baselines (Unprocessed, DeepFilterNet3, Wiener/BSRNN-TSE) on benchmark manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from voicelock_ml.config import SAMPLE_RATE
from voicelock_ml.data.dataset import BenchmarkManifestDataset
from voicelock_ml.eval.metrics import (
    compute_estoi,
    compute_pesq,
    compute_sisdr_improvement,
    compute_target_absent_suppression_db,
    compute_timing_f1,
)


def _run_spectral_subtraction(mix: np.ndarray) -> np.ndarray:
    """Deterministic Wiener/spectral-gate denoiser fallback when DeepFilterNet is unavailable."""
    t = torch.from_numpy(mix.astype(np.float32))
    win = torch.hann_window(512)
    spec = torch.stft(t, 512, hop_length=128, win_length=512, window=win, return_complex=True)
    mag = spec.abs()
    noise_floor = torch.quantile(mag, 0.15, dim=-1, keepdim=True)
    gain = torch.clamp((mag**2 - noise_floor**2) / (mag**2 + 1e-6), min=0.05, max=1.0)
    est = torch.istft(spec * gain, 512, hop_length=128, win_length=512, window=win, length=len(mix))
    return est.numpy().astype(np.float32)


def _build_baseline_runner(name: str):
    if name == "unprocessed":
        return lambda mix: mix.astype(np.float32, copy=True)
    if name == "deepfilternet3":
        try:
            from df.enhance import enhance, init_df
            from scipy.signal import resample_poly

            model, df_state, _ = init_df()

            def _run_df(mix: np.ndarray) -> np.ndarray:
                wav_48 = resample_poly(mix, 3, 1).astype(np.float32)
                out_48 = enhance(model, df_state, torch.from_numpy(wav_48).unsqueeze(0)).squeeze(0).numpy()
                return resample_poly(out_48, 1, 3)[: len(mix)].astype(np.float32)

            return _run_df
        except Exception as exc:
            print(f"[warn] DeepFilterNet3 unavailable ({exc}); falling back to Wiener baseline.")
            return _run_spectral_subtraction
    if name == "wiener":
        return _run_spectral_subtraction
    raise ValueError(f"Unknown baseline: {name}")


def evaluate_baseline(manifest_path: Path, baseline_name: str, limit: int | None = None) -> dict:
    ds = BenchmarkManifestDataset(manifest_path)
    runner = _build_baseline_runner(baseline_name)
    sisdris, pesqs, estois, f1s, absent_dbs = [], [], [], [], []

    n_items = min(len(ds), limit) if limit else len(ds)
    for idx in range(n_items):
        item = ds[idx]
        mix = item["mixture"].numpy()
        tgt = item["target"].numpy()
        est = runner(mix)
        if float(item["target_present"].item()) > 0.5:
            sisdris.append(compute_sisdr_improvement(est, tgt, mix))
            p = compute_pesq(est, tgt, SAMPLE_RATE)
            e = compute_estoi(est, tgt, SAMPLE_RATE)
            if p is not None:
                pesqs.append(p)
            if e is not None:
                estois.append(e)
            f1s.append(compute_timing_f1(est, tgt))
        else:
            absent_dbs.append(compute_target_absent_suppression_db(est, mix))

    return {
        "baseline": baseline_name,
        "manifest": str(manifest_path),
        "num_samples": n_items,
        "sisdri_db": float(np.mean(sisdris)) if sisdris else 0.0,
        "pesq_wb": float(np.mean(pesqs)) if pesqs else None,
        "estoi": float(np.mean(estois)) if estois else None,
        "timing_f1": float(np.mean(f1s)) if f1s else None,
        "absent_suppression_db": float(np.mean(absent_dbs)) if absent_dbs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate open baselines on benchmark manifests.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baselines", nargs="+", default=["unprocessed", "deepfilternet3"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    results = [evaluate_baseline(args.manifest, b, args.limit) for b in args.baselines]
    print(json.dumps(results, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
