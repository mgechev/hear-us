"""Export VoiceLock-TIGER Student & Speaker/Band Encoders to ONNX + CoreML with parity & RTF audit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch import nn

from voicelock_ml.config import STREAM_HOP_SAMPLES, STREAM_WINDOW_SAMPLES
from voicelock_ml.models.tiger_core import TIGER_16K_NFREQS, TIGER_16K_STRIDE
from voicelock_ml.models.voicelock_tiger import (
    TIGERStudentExportWrapper,
    VoiceLockTIGER,
    VoiceLockTIGERConfig,
)


class TIGERBandPromptWrapper(nn.Module):
    """Exports the 67-band STFT front-end + interpolation for one-time enrollment prompt extraction."""

    def __init__(self, model: VoiceLockTIGER) -> None:
        super().__init__()
        self.model = model

    def forward(self, enroll_spec: torch.Tensor) -> torch.Tensor:
        bn = self.model.encode_bands(enroll_spec)  # [B, 67, D, T_e]
        bsz, nband, dim, _ = bn.shape
        t_p = self.model.cfg.usef_enroll_frames
        return F.interpolate(
            bn.reshape(bsz * nband, dim, -1),
            size=t_p,
            mode="linear",
            align_corners=False,
        ).reshape(bsz, nband, dim, t_p)


class SpeakerAdapterWrapper(nn.Module):
    """Maps frozen 512-d CAM++ embedding to 256-d Student conditioning embedding (when CAM++ runs separately)."""

    def __init__(self, emb_adapter: nn.Module) -> None:
        super().__init__()
        self.emb_adapter = emb_adapter

    def forward(self, raw_emb: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb_adapter(F.normalize(raw_emb, p=2, dim=-1)), p=2, dim=-1)


def _dummy_tiger_inputs(
    cfg: VoiceLockTIGERConfig,
    window_samples: int = STREAM_WINDOW_SAMPLES,
    max_pos: int = 3,
    max_neg: int = 2,
    n_cands: int = 8,
) -> tuple[torch.Tensor, ...]:
    n_frames = window_samples // TIGER_16K_STRIDE + 1
    t_pos = max_pos * cfg.usef_enroll_frames
    t_neg = max_neg * cfg.usef_enroll_frames
    return (
        torch.randn(1, 2, TIGER_16K_NFREQS, n_frames, dtype=torch.float32),
        F.normalize(torch.randn(1, cfg.spk_emb_dim), dim=-1),
        torch.zeros(1, cfg.spk_emb_dim),
        torch.randn(1, 67, cfg.feature_dim, t_pos, dtype=torch.float32),
        torch.ones(1, t_pos, dtype=torch.float32),
        torch.zeros(1, 67, cfg.feature_dim, t_neg, dtype=torch.float32),
        torch.zeros(1, t_neg, dtype=torch.float32),
        F.normalize(torch.randn(1, n_cands, cfg.spk_emb_dim), dim=-1),
    )


def _export_student_onnx(model: VoiceLockTIGER, out_dir: Path, window_samples: int) -> Path:
    wrapper = TIGERStudentExportWrapper(model).eval().cpu()
    dummy = _dummy_tiger_inputs(model.cfg, window_samples=window_samples)
    onnx_path = out_dir / "voicelock_tiger_student_fp32.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=[
            "mix_spec", "pos_emb", "neg_emb",
            "pos_bn", "pos_tmask", "neg_bn", "neg_tmask", "cand_embs",
        ],
        output_names=["isolated_spec", "residual_spec", "presence_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return onnx_path


def _export_band_prompt_onnx(model: VoiceLockTIGER, out_dir: Path) -> Path:
    wrapper = TIGERBandPromptWrapper(model).eval().cpu()
    dummy = (torch.randn(1, 2, TIGER_16K_NFREQS, 301, dtype=torch.float32),)
    onnx_path = out_dir / "voicelock_tiger_band_prompt_fp32.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["enroll_spec"],
        output_names=["enroll_bn"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return onnx_path


def _export_speaker_adapter_onnx(model: VoiceLockTIGER, out_dir: Path) -> Path | None:
    adapter = getattr(model.speaker_encoder, "emb_adapter", None)
    if adapter is None:
        return None
    wrapper = SpeakerAdapterWrapper(adapter).eval().cpu()
    onnx_path = out_dir / "voicelock_spk_adapter_fp32.onnx"
    torch.onnx.export(
        wrapper,
        (torch.randn(1, 512, dtype=torch.float32),),
        str(onnx_path),
        input_names=["campp_emb_512"],
        output_names=["spk_emb_256"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return onnx_path


def _export_campp_int8(out_dir: Path) -> Path | None:
    try:
        from huggingface_hub import hf_hub_download
        from onnxruntime.quantization import QuantType, quantize_dynamic

        src = hf_hub_download("Wespeaker/wespeaker-voxceleb-campplus", "voxceleb_CAM++.onnx")
        dst = out_dir / "voicelock_campp_int8.onnx"
        quantize_dynamic(src, str(dst), weight_type=QuantType.QUInt8)
        return dst
    except Exception as exc:
        print(f"[warn] CAM++ ONNX quantization skipped: {exc}")
        return None


def _quantize_int8(src: Path, dst: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
    return dst


def _export_and_bench_coreml(
    model: VoiceLockTIGER, out_dir: Path, window_samples: int, n_bench: int = 15
) -> dict[str, float | bool | str]:
    try:
        import coremltools as ct

        wrapper = TIGERStudentExportWrapper(model).eval().cpu()
        dummy = _dummy_tiger_inputs(model.cfg, window_samples=window_samples)
        ep = torch.export.export(wrapper, dummy).run_decompositions({})
        # Remove no-op aten.alias nodes emitted by PyTorch 2.16 before coremltools conversion
        for node in list(ep.graph.nodes):
            if node.op == "call_function" and "alias" in str(node.target):
                node.replace_all_uses_with(node.args[0])
                ep.graph.erase_node(node)
        ep.graph.lint()
        mlmodel = ct.convert(
            ep,
            outputs=[
                ct.TensorType(name="isolated_spec"),
                ct.TensorType(name="residual_spec"),
                ct.TensorType(name="presence_logits"),
            ],
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.iOS17,
        )
        pkg_path = out_dir / "VoiceLockTIGERStudent.mlpackage"
        mlmodel.save(str(pkg_path))

        # Parity & RTF benchmark on local Apple Silicon CoreML
        spec_inputs = [inp.name for inp in mlmodel.get_spec().description.input]
        feed = {name: t.numpy() for name, t in zip(spec_inputs, dummy)}
        with torch.no_grad():
            pt_iso, _, _ = wrapper(*dummy)
        # Warmup
        out = mlmodel.predict(feed)
        cm_iso = out["isolated_spec"]
        cos = float(
            F.cosine_similarity(
                pt_iso.flatten().unsqueeze(0),
                torch.from_numpy(np.asarray(cm_iso, dtype=np.float32)).flatten().unsqueeze(0),
            ).item()
        )
        lats = []
        for _ in range(n_bench):
            t0 = time.perf_counter()
            mlmodel.predict(feed)
            lats.append(time.perf_counter() - t0)
        hop_sec = STREAM_HOP_SAMPLES / 16_000.0
        pkg_mb = sum(p.stat().st_size for p in pkg_path.rglob("*") if p.is_file()) / 1e6
        return {
            "exported": True,
            "package_mb": round(pkg_mb, 2),
            "cosine_sim": round(cos, 6),
            "median_chunk_ms": round(float(np.median(lats)) * 1000.0, 2),
            "rtf_coreml": round(float(np.median(lats)) / hop_sec, 4),
        }
    except Exception as exc:
        return {"exported": False, "error": str(exc)}


def _verify_onnx_parity_and_rtf(
    model: VoiceLockTIGER, onnx_path: Path, window_samples: int, num_clips: int = 30
) -> dict[str, float]:
    wrapper = TIGERStudentExportWrapper(model).eval().cpu()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]

    cos_sims: list[float] = []
    latencies: list[float] = []
    for _ in range(num_clips):
        inputs = _dummy_tiger_inputs(model.cfg, window_samples=window_samples)
        with torch.no_grad():
            pt_iso, _, _ = wrapper(*inputs)
        feed = {name: t.numpy() for name, t in zip(in_names, inputs)}
        t0 = time.perf_counter()
        ort_iso = sess.run(None, feed)[0]
        latencies.append(time.perf_counter() - t0)
        sim = float(
            F.cosine_similarity(
                pt_iso.flatten().unsqueeze(0),
                torch.from_numpy(ort_iso).flatten().unsqueeze(0),
            ).item()
        )
        cos_sims.append(sim)

    hop_sec = STREAM_HOP_SAMPLES / 16_000.0
    return {
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 6),
        "min_cosine_sim": round(float(np.min(cos_sims)), 6),
        "median_chunk_ms": round(float(np.median(latencies)) * 1000.0, 2),
        "rtf_cpu": round(float(np.median(latencies)) / hop_sec, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VoiceLock-TIGER Student to ONNX & CoreML.")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--num-blocks", type=int, default=4)
    parser.add_argument("--window-sec", type=float, default=1.28)
    parser.add_argument("--out-dir", type=Path, default=Path("exports_tiger"))
    parser.add_argument("--parity-clips", type=int, default=20)
    parser.add_argument("--skip-coreml", action="store_true")
    parser.add_argument("--skip-campp", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    window_samples = int(round(args.window_sec * 16_000))

    if args.ckpt and args.ckpt.exists():
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        raw_cfg = ckpt.get("config") or VoiceLockTIGERConfig(num_blocks=args.num_blocks)
        cfg = VoiceLockTIGERConfig(
            **{**raw_cfg.__dict__, "pretrained_tiger_repo": None, "gradient_checkpointing": False}
        )
        model = VoiceLockTIGER(cfg)
        model.load_state_dict(ckpt["model"], strict=False)
    else:
        cfg = VoiceLockTIGERConfig(
            num_blocks=args.num_blocks,
            use_wavlm=False,
            use_pretrained_campp=False,
            pretrained_tiger_repo=None,
        )
        model = VoiceLockTIGER(cfg)
    model.eval().cpu()

    fp32_onnx = _export_student_onnx(model, args.out_dir, window_samples)
    int8_onnx = _quantize_int8(fp32_onnx, args.out_dir / "voicelock_tiger_student_int8.onnx")
    band_onnx = _export_band_prompt_onnx(model, args.out_dir)
    adapter_onnx = _export_speaker_adapter_onnx(model, args.out_dir)
    campp_onnx = None if args.skip_campp else _export_campp_int8(args.out_dir)

    fp32_metrics = _verify_onnx_parity_and_rtf(model, fp32_onnx, window_samples, args.parity_clips)
    int8_metrics = _verify_onnx_parity_and_rtf(model, int8_onnx, window_samples, min(10, args.parity_clips))
    coreml_metrics = {"exported": False} if args.skip_coreml else _export_and_bench_coreml(model, args.out_dir, window_samples)

    total_mb = (
        int8_onnx.stat().st_size
        + band_onnx.stat().st_size
        + (adapter_onnx.stat().st_size if adapter_onnx else 0)
        + (campp_onnx.stat().st_size if campp_onnx else 0)
    ) / 1e6
    report = {
        "num_blocks": model.cfg.num_blocks,
        "window_sec": args.window_sec,
        "student_fp32_mb": round(fp32_onnx.stat().st_size / 1e6, 2),
        "student_int8_mb": round(int8_onnx.stat().st_size / 1e6, 2),
        "band_prompt_mb": round(band_onnx.stat().st_size / 1e6, 2),
        "campp_int8_mb": round(campp_onnx.stat().st_size / 1e6, 2) if campp_onnx else None,
        "total_int8_bundle_mb": round(total_mb, 2),
        "fp32_parity": fp32_metrics,
        "int8_parity": int8_metrics,
        "coreml": coreml_metrics,
    }
    print(json.dumps(report, indent=2))
    (args.out_dir / "export_tiger_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
