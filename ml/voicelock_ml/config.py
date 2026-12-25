"""Central configuration dataclasses and acoustic constants for VoiceLock ML."""

from dataclasses import dataclass, field

SAMPLE_RATE = 16_000
N_FFT = 512
HOP_LENGTH = 128
WIN_LENGTH = 512
N_FREQ_BINS = N_FFT // 2 + 1  # 257

# Streaming geometry: 1.6 s context, 320 ms hop, 320 ms lookahead (multiples of 128)
STREAM_WINDOW_SAMPLES = 25_600
STREAM_HOP_SAMPLES = 5_120
STREAM_LOOKAHEAD_SAMPLES = 5_120
STREAM_LOOKAHEAD_FRAMES = STREAM_LOOKAHEAD_SAMPLES // HOP_LENGTH  # 40 frames

DEFAULT_SPK_EMB_DIM = 256
DEFAULT_PROMPT_FRAMES = 24
DEFAULT_ENROLL_SEC = 4.0
DEFAULT_MIX_SEC = 4.0


@dataclass(frozen=True)
class AudioConfig:
    """Front-end STFT and streaming frame geometry."""

    sample_rate: int = SAMPLE_RATE
    n_fft: int = N_FFT
    hop_length: int = HOP_LENGTH
    win_length: int = WIN_LENGTH
    n_mels: int = 80
    window_samples: int = STREAM_WINDOW_SAMPLES
    hop_samples: int = STREAM_HOP_SAMPLES
    lookahead_samples: int = STREAM_LOOKAHEAD_SAMPLES

    @property
    def n_freq_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def lookahead_frames(self) -> int:
        return self.lookahead_samples // self.hop_length


@dataclass(frozen=True)
class TeacherConfig:
    """Hyperparameters for VoiceLock-Teacher (full-capacity offline SOTA model)."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    emb_dim: int = 128
    num_blocks: int = 6
    num_heads: int = 4
    ffn_dim: int = 256
    conv_kernel: int = 4
    spk_emb_dim: int = DEFAULT_SPK_EMB_DIM
    prompt_frames: int = DEFAULT_PROMPT_FRAMES
    use_wavlm: bool = True
    use_pretrained_campp: bool = False
    wavlm_model_name: str = "microsoft/wavlm-large"
    wavlm_freeze: bool = True
    wavlm_lora_rank: int = 0
    wavlm_lora_top_layers: int = 6
    gradient_checkpointing: bool = True
    dropout: float = 0.05


@dataclass(frozen=True)
class StudentConfig:
    """Hyperparameters for VoiceLock-Student (<30 MB on-device streaming model)."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    emb_dim: int = 96
    num_blocks: int = 4
    num_heads: int = 4
    ffn_dim: int = 192
    conv_kernel: int = 4
    spk_emb_dim: int = DEFAULT_SPK_EMB_DIM
    prompt_frames: int = 16
    lookahead_frames: int | None = STREAM_LOOKAHEAD_FRAMES
    teacher_emb_dim: int = 128
    use_pretrained_campp: bool = False
    use_high_res_bands: bool = False
    dropout: float = 0.0
