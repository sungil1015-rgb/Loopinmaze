"""Configuration & official Core-4 / 5-Band definitions for LoopInMaze (Candidate A: dim=128, h=4, D_eff=16)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

LoopLossMode = Literal["final", "random_depth", "multistep"]
PrecisionMode = Literal["bf16", "fp32"]

# Official Core-4 Roster (maps 1:1 to GPUs 0..3, all D_eff=16, dim=128, n_heads=4, d_head=32)
# Exact geometric recurrence spectrum: (L_phys, K) = (1,16), (2,8), (4,4), (16,1)
CORE4_ARCHS: tuple[str, ...] = ("ouro-1x16", "ouro-2x8", "ouro-4x4", "deep-16")

# Official 5 Disjoint + Full 15x15 Difficulty Bands
DIFFICULTY_BANDS: dict[str, tuple[int, int, str]] = {
    "easy":    (4,  12, "data/easy_d4-12.pt"),
    "mid":     (13, 22, "data/mid_d13-22.pt"),
    "hard":    (23, 32, "data/hard_d23-32.pt"),
    "extreme": (33, 42, "data/extreme_d33-42.pt"),
    "full":    (4,  42, "data/full_d4-42.pt"),
}


@dataclass
class ModelConfig:
    # Official Core-4 compact models (@ dim=128, n_heads=4, d_head=32, D_eff=16):
    #   - ouro-2x8  : 2 physical layers x 8 loops  (0.427M params)
    #   - ouro-4x4  : 4 physical layers x 4 loops  (0.854M params)
    #   - basis4-16 : 16 layers mixing 4 bases     (0.857M params, iso-param w/ ouro-4x4)
    #   - deep-16   : 16 untied layers             (3.413M params)
    arch: str = "ouro-2x8"
    dim: int = 128
    n_heads: int = 4  # d_head = 32 -> preserves 2D RoPE frequency spectrum
    ffn_multiple_of: int = 64
    vocab_size: int = 4   # 0=WALL, 1=FREE, 2=START, 3=GOAL (or 68 for Fog Maze)
    num_classes: int = 2  # 2=(OFF_PATH, ON_PATH) or 3=(WALL, FREE, PATH)
    max_grid_size: int = 64
    use_2d_rope: bool = True
    attn_mask_mode: str = "global"  # "global" | "static_wall" | "no_wall" | "nb4" (|dr|+|dc|<=1) | "win3" | "win5" | "win7"
    emb_init_mode: str = "default"  # "default" (N(0,1)) | "ortho_unit" (orthonormal rows, ||e_i||_2 = 1.0)
    n_registers: int = 0  # Optional learnable register tokens appended to grid tokens (0 = off)
    register_pos_mode: str = "none"  # "none" (positionless) | "grid" (m*m spatial anchors with 2D RoPE)
    zero_init: bool = True
    drop_path_rate: float = 0.0  # Optional Stochastic Depth for deep-N / basisM-N / hashM-N
    layer_shuffle: bool = False  # Randomly permute layer execution order each training step (deep-N)
    layer_shuffle_mode: str = "chunk"  # "chunk" (shuffle M-layer blocks globally) | "within_stage" (shuffle inside fixed M-layer stages) | "comp_loop2" (hhash2 complement-pair 2x(N/2) stochastic loop)
    layer_shuffle_group: int = 1  # Group size M dividing n_layers (1=full 16!, 2=2x8 blocks, 4=4x4 blocks)
    bus_dim: int = 0  # Optional shared narrow residual bus width (0 = disabled, standard dim)
    norm_eps: float = 1e-5
    hash_seed: int = 1337

    def parse_arch(self) -> tuple[str, int, int]:
        """Return (model_type, param_a, param_b):
          - ('looped', n_recurrent_layers, K_max) for 'ouro-LxK'
          - ('basis',  basis_rank, n_layers)      for 'basisM-N'
          - ('hash',   hash_mult,  n_layers)      for 'hashM-N'
          - ('hhash',  hash_buckets, n_layers)    for 'hhashM-N'
          - ('untied', n_layers, 1)               for 'deep-N'
        """
        m_ouro = re.fullmatch(r"ouro-(\d+)x(\d+)", self.arch)
        if m_ouro:
            return "looped", int(m_ouro.group(1)), int(m_ouro.group(2))
        m_basis = re.fullmatch(r"basis(\d+)-(\d+)", self.arch)
        if m_basis:
            return "basis", int(m_basis.group(1)), int(m_basis.group(2))
        m_hash = re.fullmatch(r"hash(\d+)-(\d+)", self.arch)
        if m_hash:
            return "hash", int(m_hash.group(1)), int(m_hash.group(2))
        m_hhash = re.fullmatch(r"hhash(\d+)-(\d+)", self.arch)
        if m_hhash:
            return "hhash", int(m_hhash.group(1)), int(m_hhash.group(2))
        m_deep = re.fullmatch(r"deep-(\d+)", self.arch)
        if m_deep:
            return "untied", int(m_deep.group(1)), 1
        raise ValueError(
            f"Unsupported arch {self.arch!r}. Use 'ouro-LxK' (e.g. ouro-2x8, ouro-4x4), "
            f"'basisM-N' (e.g. basis4-16), 'hashM-N' (e.g. hash2-16), "
            f"'hhashM-N' (e.g. hhash4-16), or 'deep-N' (e.g. deep-16)."
        )

    @property
    def head_dim(self) -> int:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        return self.dim // self.n_heads

    @property
    def effective_depth(self) -> int:
        mtype, a, b = self.parse_arch()
        if mtype == "looped":
            return a * b
        if mtype in ("basis", "hash", "hhash"):
            return b
        return a

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class TrainConfig:
    dataset_path: str = ""
    save_dir: str = "outputs/debug"
    train_size: int | None = 50000
    val_size: int = 2048

    # Optimization (fast Blackwell defaults)
    total_steps: int = 20000
    batch_size: int = 128
    lr: float = 5e-4
    min_lr_ratio: float = 0.1
    wd: float = 0.01
    no_alpha_wd: bool = True  # Exclude basis mixing scalars & 1D norms from weight decay
    warmup_steps: int = 500
    grad_clip: float = 1.0
    precision: PrecisionMode = "bf16"
    compile_model: bool = True
    gpu_resident_data: bool = True
    train_d4_aug: bool = False

    # Loop-specific training loss
    loop_loss_mode: LoopLossMode = "final"
    loop_min_k: int = 4
    wall_loss_target: int = 0  # 0 = supervise walls as OFF_PATH (class 0, default); -100 = ignore wall tokens
    layer_cos_weight: float = 0.0  # Optional adjacent-layer cosine penalty lambda * mean(1 - cos(h_l, h_{l+1}))

    # Logging, eval & checkpoints
    log_interval: int = 2000
    eval_interval: int = 2000
    ckpt_interval: int = 10000
    blind_test: bool = True
    seed: int = 42
    device: str = "cuda"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
