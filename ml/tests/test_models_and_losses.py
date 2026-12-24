"""Behavioral tests for Teacher, Student, causal lookahead, CFM refiner, and losses."""

from __future__ import annotations

import torch

from voicelock_ml.config import StudentConfig, TeacherConfig
from voicelock_ml.losses.composite import LossWeights, VoiceLockTeacherLoss
from voicelock_ml.losses.distillation import VoiceLockDistillationLoss
from voicelock_ml.models.cfm_refiner import OneStepCFMRefiner
from voicelock_ml.models.student import VoiceLockStudent
from voicelock_ml.models.teacher import VoiceLockTeacher
from voicelock_ml.models.voicelock_tiger import VoiceLockTIGER, VoiceLockTIGERConfig


def _dummy_batch(bsz: int = 2, mix_len: int = 16_000, enroll_len: int = 16_000) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    return {
        "mixture": torch.randn(bsz, mix_len),
        "target": torch.randn(bsz, mix_len),
        "residual": torch.randn(bsz, mix_len),
        "pos_enrolls": torch.randn(bsz, 2, enroll_len),
        "pos_mask": torch.tensor([[1.0, 1.0], [1.0, 0.0]])[:bsz],
        "neg_enrolls": torch.randn(bsz, 1, enroll_len),
        "neg_mask": torch.tensor([[1.0], [0.0]])[:bsz],
        "cand_enrolls": torch.randn(bsz, 4, enroll_len),
        "cand_labels": torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])[:bsz],
        "target_present": torch.tensor([1.0, 0.0])[:bsz],
    }


def test_teacher_forward_backward_with_present_and_absent_targets() -> None:
    cfg = TeacherConfig(use_wavlm=False, num_blocks=2, emb_dim=64, ffn_dim=128, gradient_checkpointing=False)
    model = VoiceLockTeacher(cfg)
    batch = _dummy_batch(bsz=2)

    out = model(
        batch["mixture"], batch["pos_enrolls"], batch["pos_mask"],
        batch["neg_enrolls"], batch["neg_mask"], batch["cand_enrolls"],
    )
    assert out.isolated_wav.shape == batch["mixture"].shape
    assert out.residual_wav.shape == batch["mixture"].shape
    assert out.presence_logits is not None and out.presence_logits.shape == (2, 4)

    criterion = VoiceLockTeacherLoss(LossWeights(wavlm_perceptual=0.0))
    loss, stats = criterion(out, batch, speaker_encoder=model.speaker_encoder)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert "sisdr_loss" in stats and "silence" in stats


def test_student_size_budget_and_distillation_gradients() -> None:
    t_cfg = TeacherConfig(use_wavlm=False, num_blocks=2, emb_dim=64, ffn_dim=128, gradient_checkpointing=False)
    s_cfg = StudentConfig(teacher_emb_dim=64)
    teacher = VoiceLockTeacher(t_cfg).eval()
    student = VoiceLockStudent(s_cfg)

    n_params = sum(p.numel() for p in student.parameters())
    assert n_params < 12_000_000, f"Student too large: {n_params/1e6:.2f}M params"

    batch = _dummy_batch(bsz=2)
    with torch.no_grad():
        t_out = teacher(
            batch["mixture"], batch["pos_enrolls"], batch["pos_mask"],
            batch["neg_enrolls"], batch["neg_mask"], batch["cand_enrolls"],
        )
    s_out = student(
        batch["mixture"], batch["pos_enrolls"], batch["pos_mask"],
        batch["neg_enrolls"], batch["neg_mask"], batch["cand_enrolls"],
    )
    loss, _ = VoiceLockDistillationLoss()(s_out, t_out, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())


def test_cfm_refiner_one_step_is_identity_at_init_and_trains() -> None:
    refiner = OneStepCFMRefiner(channels=32, num_layers=2)
    anchor = torch.randn(2, 2, 257, 64)
    mix = torch.randn(2, 2, 257, 64)
    target = torch.randn(2, 2, 257, 64)

    refined = refiner.refine_one_step(anchor, mix)
    torch.testing.assert_close(refined, anchor)

    loss = refiner.training_loss(target, anchor, mix)
    assert torch.isfinite(loss)
    loss.backward()
    assert refiner.head.weight.grad is not None


def test_voicelock_tiger_forward_backward_with_usef_conditioning() -> None:
    cfg = VoiceLockTIGERConfig(
        num_blocks=2,
        use_wavlm=False,
        use_pretrained_campp=False,
        pretrained_tiger_repo=None,
    )
    model = VoiceLockTIGER(cfg)
    batch = _dummy_batch(bsz=2)
    out = model(
        batch["mixture"], batch["pos_enrolls"], batch["pos_mask"],
        batch["neg_enrolls"], batch["neg_mask"], batch["cand_enrolls"],
    )
    assert out.isolated_wav.shape == batch["mixture"].shape
    assert out.residual_wav.shape == batch["mixture"].shape
    assert out.presence_logits is not None and out.presence_logits.shape == (2, 4)

    loss, _ = VoiceLockTeacherLoss(LossWeights(wavlm_perceptual=0.0))(
        out, batch, speaker_encoder=model.speaker_encoder
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
