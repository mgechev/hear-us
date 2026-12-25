"""Export VoiceLock-PIT-Student / PIT-Ultra & VoxCeleb2 CAM++ to ONNX + CoreML with parity & RTF audit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from voicelock_ml.config import N_FREQ_BINS, STREAM_HOP_SAMPLES, STREAM_WINDOW_SAMPLES
from voicelock_ml.models.pit_student import (
    PITStudentConfig,
    PITStudentExportWrapper,
    VoiceLockPITStudent,
)


def _export_pit_onnx(model: VoiceLockPITStudent, out_dir: Path, window_samples: int) -> tuple[Path, Path]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    wrapper = PITStudentExportWrapper(model).eval().cpu()
    n_frames = window_samples // model.cfg.audio.hop_length + 1
    dummy = (torch.randn(1, 2, N_FREQ_BINS, n_frames, dtype=torch.float32),)
    fp32 = out_dir / "voicelock_pit_fp32.onnx"
    int8 = out_dir / "voicelock_pit_int8.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32),
        input_names=["mix_spec"],
        output_names=["stem0_spec", "stem1_spec"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    return fp32, int8


def _export_campp_int8(out_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = hf_hub_download("Wespeaker/wespeaker-voxceleb-campplus", "voxceleb_CAM++.onnx")
    dst = out_dir / "voicelock_campp_int8.onnx"
    quantize_dynamic(src, str(dst), weight_type=QuantType.QUInt8)
    return dst


def _export_and_bench_coreml(
    model: VoiceLockPITStudent, out_dir: Path, window_samples: int, num_clips: int = 20
) -> dict[str, float | bool | str]:
    try:
        import coremltools as ct

        wrapper = PITStudentExportWrapper(model).eval().cpu()
        n_frames = window_samples // model.cfg.audio.hop_length + 1
        dummy = (torch.randn(1, 2, N_FREQ_BINS, n_frames, dtype=torch.float32),)
        ep = torch.export.export(wrapper, dummy).run_decompositions({})
        for node in list(ep.graph.nodes):
            if node.op == "call_function" and "alias" in str(node.target):
                node.replace_all_uses_with(node.args[0])
                ep.graph.erase_node(node)
        ep.graph.lint()

        mlmodel = ct.convert(
            ep,
            outputs=[ct.TensorType(name="stem0_spec"), ct.TensorType(name="stem1_spec")],
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.iOS17,
            compute_units=ct.ComputeUnit.CPU_AND_GPU,
        )
        pkg = out_dir / "VoiceLockSeparator.mlpackage"
        mlmodel.save(str(pkg))

        in_name = mlmodel.get_spec().description.input[0].name
        cos_sims, lats = [], []
        for _ in range(num_clips):
            x = torch.randn(1, 2, N_FREQ_BINS, n_frames, dtype=torch.float32)
            with torch.no_grad():
                pt0, _ = wrapper(x)
            t0 = time.perf_counter()
            out = mlmodel.predict({in_name: x.numpy()})["stem0_spec"]
            lats.append(time.perf_counter() - t0)
            cos_sims.append(
                float(
                    F.cosine_similarity(
                        pt0.flatten().unsqueeze(0),
                        torch.from_numpy(np.asarray(out, dtype=np.float32)).flatten().unsqueeze(0),
                    ).item()
                )
            )
        pkg_mb = sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6
        hop_sec = STREAM_HOP_SAMPLES / 16_000.0
        return {
            "exported": True,
            "package_mb": round(pkg_mb, 2),
            "mean_cosine_sim": round(float(np.mean(cos_sims)), 6),
            "min_cosine_sim": round(float(np.min(cos_sims)), 6),
            "median_chunk_ms": round(float(np.median(lats)) * 1000.0, 2),
            "rtf_coreml": round(float(np.median(lats)) / hop_sec, 4),
        }
    except Exception as exc:
        return {"exported": False, "error": str(exc)}


def _bench_onnx(model: VoiceLockPITStudent, onnx_path: Path, window_samples: int, num_clips: int = 50) -> dict[str, float]:
    wrapper = PITStudentExportWrapper(model).eval().cpu()
    n_frames = window_samples // model.cfg.audio.hop_length + 1
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    cos_sims, lats = [], []
    for _ in range(num_clips):
        x = torch.randn(1, 2, N_FREQ_BINS, n_frames, dtype=torch.float32)
        with torch.no_grad():
            pt0, _ = wrapper(x)
        t0 = time.perf_counter()
        out0 = sess.run(None, {in_name: x.numpy()})[0]
        lats.append(time.perf_counter() - t0)
        cos_sims.append(
            float(
                F.cosine_similarity(
                    pt0.flatten().unsqueeze(0),
                    torch.from_numpy(out0).flatten().unsqueeze(0),
                ).item()
            )
        )
    hop_sec = STREAM_HOP_SAMPLES / 16_000.0
    return {
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 6),
        "min_cosine_sim": round(float(np.min(cos_sims)), 6),
        "median_chunk_ms": round(float(np.median(lats)) * 1000.0, 2),
        "rtf_cpu": round(float(np.median(lats)) / hop_sec, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VoiceLock-PIT Student/Ultra + CAM++ to ONNX & CoreML.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("ml/exports"))
    parser.add_argument("--window-sec", type=float, default=1.28)
    parser.add_argument("--parity-clips", type=int, default=50)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    window_samples = int(round(args.window_sec * 16_000))
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or PITStudentConfig()
    model = VoiceLockPITStudent(cfg).eval().cpu()
    model.load_state_dict(ckpt["model"], strict=True)

    fp32, int8 = _export_pit_onnx(model, args.out_dir, window_samples)
    campp = _export_campp_int8(args.out_dir)
    fp32_m = _bench_onnx(model, fp32, window_samples, args.parity_clips)
    int8_m = _bench_onnx(model, int8, window_samples, min(20, args.parity_clips))
    coreml_m = _export_and_bench_coreml(model, args.out_dir, window_samples, min(20, args.parity_clips))

    report = {
        "config": {
            "emb_dim": cfg.emb_dim,
            "num_blocks": cfg.num_blocks,
            "ffn_dim": cfg.ffn_dim,
            "use_high_res_bands": cfg.use_high_res_bands,
            "window_sec": args.window_sec,
        },
        "pit_fp32_mb": round(fp32.stat().st_size / 1e6, 2),
        "pit_int8_mb": round(int8.stat().st_size / 1e6, 2),
        "campp_int8_mb": round(campp.stat().st_size / 1e6, 2),
        "total_int8_bundle_mb": round((int8.stat().st_size + campp.stat().st_size) / 1e6, 2),
        "fp32_parity": fp32_m,
        "int8_parity": int8_m,
        "coreml": coreml_m,
    }
    print(json.dumps(report, indent=2))
    (args.out_dir / "export_pit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
