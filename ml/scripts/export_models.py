"""Export VoiceLock-Student & Speaker Encoder to ONNX (FP32/FP16/INT8) + CoreML + parity & RTF check."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from voicelock_ml.config import (
    N_FREQ_BINS,
    STREAM_HOP_SAMPLES,
    STREAM_WINDOW_SAMPLES,
    StudentConfig,
)
from voicelock_ml.models.speaker_encoder import PretrainedCAMPPlusEncoder, SpeakerExportWrapper
from voicelock_ml.models.student import StudentExportWrapper, VoiceLockStudent


class CAMPPlusPromptAdapterWrapper(torch.nn.Module):
    """Exports the lightweight trainable prompt adapter paired with frozen VoxCeleb2 CAM++."""

    def __init__(self, encoder: PretrainedCAMPPlusEncoder) -> None:
        super().__init__()
        self.emb_adapter = encoder.emb_adapter
        self.token_from_emb = encoder.token_from_emb
        self.frame_encoder = encoder.frame_encoder
        self.prompt_attn = encoder.prompt_attn

    def forward(self, fbank: torch.Tensor, raw_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        norm_raw = F.normalize(raw_emb, p=2, dim=-1)
        emb = F.normalize(self.emb_adapter(norm_raw), p=2, dim=-1)
        seq = self.frame_encoder(fbank)
        weights = torch.softmax(self.prompt_attn(seq), dim=-1)
        frame_tokens = torch.bmm(weights, seq.transpose(1, 2))
        tokens = frame_tokens + self.token_from_emb(norm_raw).unsqueeze(1)
        return emb, tokens


def _dummy_student_inputs(cfg: StudentConfig) -> tuple[torch.Tensor, ...]:
    n_frames = STREAM_WINDOW_SAMPLES // cfg.audio.hop_length + 1  # 201 frames for 1.6s window
    max_pos_tokens = 3 * cfg.prompt_frames
    max_neg_tokens = 2 * cfg.prompt_frames
    n_cands = 8
    return (
        torch.randn(1, 2, N_FREQ_BINS, n_frames, dtype=torch.float32),
        F.normalize(torch.randn(1, cfg.spk_emb_dim), dim=-1),
        torch.zeros(1, cfg.spk_emb_dim),
        torch.randn(1, max_pos_tokens, cfg.emb_dim),
        torch.ones(1, max_pos_tokens),
        torch.zeros(1, max_neg_tokens, cfg.emb_dim),
        torch.zeros(1, max_neg_tokens),
        F.normalize(torch.randn(1, n_cands, cfg.spk_emb_dim), dim=-1),
    )


def _export_student_onnx(student: VoiceLockStudent, out_dir: Path) -> Path:
    wrapper = StudentExportWrapper(student).eval().cpu()
    dummy = _dummy_student_inputs(student.cfg)
    onnx_path = out_dir / "voicelock_student_fp32.onnx"
    input_names = [
        "mix_spec", "pos_emb", "neg_emb",
        "pos_tokens", "pos_token_mask",
        "neg_tokens", "neg_token_mask", "cand_embs",
    ]
    output_names = ["isolated_spec", "residual_spec", "presence_logits"]
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return onnx_path


def _export_speaker_onnx(student: VoiceLockStudent, out_dir: Path) -> Path:
    if isinstance(student.speaker_encoder, PretrainedCAMPPlusEncoder):
        adapter = CAMPPlusPromptAdapterWrapper(student.speaker_encoder).eval().cpu()
        dummy_fbank = torch.randn(1, 80, 401, dtype=torch.float32)
        dummy_raw = F.normalize(torch.randn(1, 512, dtype=torch.float32), dim=-1)
        adapter_path = out_dir / "voicelock_prompt_adapter_fp32.onnx"
        torch.onnx.export(
            adapter,
            (dummy_fbank, dummy_raw),
            str(adapter_path),
            input_names=["log_mel_80", "campp_emb_512"],
            output_names=["speaker_emb", "prompt_tokens"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        from huggingface_hub import hf_hub_download

        campp_src = hf_hub_download("Wespeaker/wespeaker-voxceleb-campplus", "voxceleb_CAM++.onnx")
        campp_dst = out_dir / "voicelock_speaker_fp32.onnx"
        campp_dst.write_bytes(Path(campp_src).read_bytes())
        return campp_dst

    encoder = SpeakerExportWrapper(student.speaker_encoder).eval().cpu()
    dummy_fbank = torch.randn(1, 80, 401, dtype=torch.float32)  # 4s @ 10ms hop
    onnx_path = out_dir / "voicelock_speaker_fp32.onnx"
    torch.onnx.export(
        encoder,
        (dummy_fbank,),
        str(onnx_path),
        input_names=["log_mel_80"],
        output_names=["speaker_emb", "prompt_tokens"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return onnx_path


def _quantize_onnx_int8(src_onnx: Path, dst_onnx: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src_onnx), str(dst_onnx), weight_type=QuantType.QUInt8)
    return dst_onnx


def _export_coreml(student: VoiceLockStudent, out_dir: Path) -> Path | None:
    try:
        import coremltools as ct

        wrapper = StudentExportWrapper(student).eval().cpu()
        dummy = _dummy_student_inputs(student.cfg)
        ep = torch.export.export(wrapper, dummy).run_decompositions({})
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
        pkg_path = out_dir / "VoiceLockStudent.mlpackage"
        mlmodel.save(str(pkg_path))

        if isinstance(student.speaker_encoder, PretrainedCAMPPlusEncoder):
            spk_wrap = CAMPPlusPromptAdapterWrapper(student.speaker_encoder).eval().cpu()
            spk_ep = torch.export.export(
                spk_wrap, (torch.randn(1, 80, 401), F.normalize(torch.randn(1, 512), dim=-1))
            ).run_decompositions({})
        else:
            spk_wrap = SpeakerExportWrapper(student.speaker_encoder).eval().cpu()
            spk_ep = torch.export.export(spk_wrap, (torch.randn(1, 80, 401),)).run_decompositions({})
        spk_ml = ct.convert(
            spk_ep,
            outputs=[
                ct.TensorType(name="speaker_emb"),
                ct.TensorType(name="prompt_tokens"),
            ],
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.iOS17,
        )
        spk_ml.save(str(out_dir / "VoiceLockSpeaker.mlpackage"))
        return pkg_path
    except Exception as exc:
        print(f"[warn] CoreML export skipped/failed: {exc}")
        return None


def _verify_onnx_parity_and_rtf(
    student: VoiceLockStudent, onnx_path: Path, num_clips: int = 50
) -> dict[str, float]:
    wrapper = StudentExportWrapper(student).eval().cpu()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]

    cos_sims: list[float] = []
    latencies: list[float] = []
    for _ in range(num_clips):
        inputs = _dummy_student_inputs(student.cfg)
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
    median_ms = float(np.median(latencies)) * 1000.0
    rtf = float(np.median(latencies)) / hop_sec
    return {
        "mean_cosine_sim": round(float(np.mean(cos_sims)), 6),
        "min_cosine_sim": round(float(np.min(cos_sims)), 6),
        "median_chunk_ms": round(median_ms, 2),
        "rtf_cpu": round(rtf, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export VoiceLock-Student to ONNX and CoreML.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional Student checkpoint; uses init weights if omitted.")
    parser.add_argument("--out-dir", type=Path, default=Path("exports"))
    parser.add_argument("--parity-clips", type=int, default=50)
    parser.add_argument("--skip-coreml", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.ckpt and args.ckpt.exists():
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        student = VoiceLockStudent(ckpt.get("config") or StudentConfig())
        student.load_state_dict(ckpt["model"], strict=False)
    else:
        student = VoiceLockStudent(StudentConfig())
    student.eval().cpu()

    fp32_onnx = _export_student_onnx(student, args.out_dir)
    int8_onnx = _quantize_onnx_int8(fp32_onnx, args.out_dir / "voicelock_student_int8.onnx")
    spk_fp32 = _export_speaker_onnx(student, args.out_dir)
    spk_int8 = _quantize_onnx_int8(spk_fp32, args.out_dir / "voicelock_speaker_int8.onnx")
    coreml_pkg = None if args.skip_coreml else _export_coreml(student, args.out_dir)

    fp32_metrics = _verify_onnx_parity_and_rtf(student, fp32_onnx, args.parity_clips)
    int8_metrics = _verify_onnx_parity_and_rtf(student, int8_onnx, min(15, args.parity_clips))

    report = {
        "student_fp32_mb": round(fp32_onnx.stat().st_size / 1e6, 2),
        "student_int8_mb": round(int8_onnx.stat().st_size / 1e6, 2),
        "speaker_int8_mb": round(spk_int8.stat().st_size / 1e6, 2),
        "total_int8_bundle_mb": round((int8_onnx.stat().st_size + spk_int8.stat().st_size) / 1e6, 2),
        "coreml_exported": coreml_pkg is not None,
        "fp32_parity": fp32_metrics,
        "int8_parity": int8_metrics,
    }
    print(json.dumps(report, indent=2))
    (args.out_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if fp32_metrics["min_cosine_sim"] < 0.995:
        raise SystemExit(f"FP32 ONNX parity failed: min_cosine_sim={fp32_metrics['min_cosine_sim']}")


if __name__ == "__main__":
    main()
