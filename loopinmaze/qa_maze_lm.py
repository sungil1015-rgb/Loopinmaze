"""Pure 1D Causal QA Maze-LM (ASCII Maze Prompt -> Shortest-Path Completion).

100% standard 1D Causal Decoder (1D RoPE, is_causal=True, Pre-RMSNorm + SwiGLU, zero_init):
  Vocab (13 tokens):
    0=PAD, 1=BOS, 2=SEP, 3=EOS, 4=NL,
    5=WALL(#), 6=FREE(.), 7=START(S), 8=GOAL(G),
    9=U, 10=D, 11=L, 12=R

  Sequence layout for a G x G maze (prompt_len = 1 + G*(G+1) + 1 = 242 for 15x15):
    <BOS> row_0 <NL> row_1 <NL> ... row_{G-1} <NL> <SEP> a_1 a_2 ... a_d <EOS> [PAD...]

  Training loss:
    Standard 1-step shifted causal Cross-Entropy ONLY on answer tokens (a_1..a_d, <EOS>);
    prompt tokens and PAD are masked with -100.

  Inference:
    Fast exact KV-cache rollout: 1 causal prefill pass over the prompt (242 tokens),
    followed by T=1 cached decode steps until <EOS> or max_new_tokens.
"""
from __future__ import annotations

import math
import re
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
EOS_ID = 3
NL_ID = 4
WALL_ID = 5
FREE_ID = 6
START_ID = 7
GOAL_ID = 8
ACT_U = 9
ACT_D = 10
ACT_L = 11
ACT_R = 12
VOCAB_SIZE = 13

# Extended tokens for prompt_format="obs225" (keeps 0..12 identical to ascii):
#   13..28 : OBS_0..OBS_15 (4-bit UDLR open-neighbor mask for corridor/S/G cells)
#   29..53 : COORD_0..COORD_24 (row/col coordinates for S and G prefix, supports up to 25x25)
OBS_BASE = 13
COORD_BASE = 29
MAX_COORD = 25
COORD_IGNORE_U8 = 255
VOCAB_SIZE_OBS225 = COORD_BASE + MAX_COORD  # 54


def vocab_size_for_format(prompt_format: str, answer_format: str = "action") -> int:
    if answer_format not in ("action", "coord_cot"):
        raise ValueError(f"Unsupported answer_format: {answer_format!r}")
    if prompt_format == "obs225" or answer_format == "coord_cot":
        return VOCAB_SIZE_OBS225
    if prompt_format == "ascii":
        return VOCAB_SIZE
    raise ValueError(f"Unsupported prompt_format: {prompt_format!r}")

# Map raw maze15 grid cell values (0=WALL, 1=FREE, 2=START, 3=GOAL) -> LM vocab IDs
CELL_TO_VOCAB = np.array([WALL_ID, FREE_ID, START_ID, GOAL_ID], dtype=np.uint8)
DELTA_TO_ACT = {(-1, 0): ACT_U, (1, 0): ACT_D, (0, -1): ACT_L, (0, 1): ACT_R}
ACT_TO_DELTA = {ACT_U: (-1, 0), ACT_D: (1, 0), ACT_L: (0, -1), ACT_R: (0, 1)}


@dataclass
class QAMazeLMConfig:
    arch: str = "ouro-4x4"  # ouro-1x16 | ouro-2x8 | ouro-4x4 | basis2-16 | hash1-16 | deep-16 | deep-4
    dim: int = 128
    n_heads: int = 4
    ffn_multiple_of: int = 64
    vocab_size: int = VOCAB_SIZE
    prompt_format: str = "ascii"  # ascii | obs225
    answer_format: str = "action"  # action | coord_cot
    aux_coord_head: bool = False  # training/diag linear heads predicting current (r_k, c_k) without extra tokens
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rope_mode: str = "1d"  # 1d | rct3d | none
    wall_mode: str = "global"  # global | static_wall | no_wall_kv
    default_grid_size: int = 15
    zero_init: bool = True
    layer_shuffle: bool = False
    layer_shuffle_mode: str = "chunk"
    layer_shuffle_group: int = 1
    bus_dim: int = 0
    norm_eps: float = 1e-5
    hash_seed: int = 1337
    hhash_balanced: bool = False

    def parse_plc(self) -> tuple[int, int, int, int]:
        m = re.fullmatch(r"plc-(\d+)\+(\d+)x(\d+)\+(\d+)", self.arch)
        if not m:
            raise ValueError(f"Not a plc arch: {self.arch!r}")
        return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))

    def parse_arch(self) -> tuple[str, int, int]:
        m_o = re.fullmatch(r"ouro-(\d+)x(\d+)", self.arch)
        if m_o:
            return "looped", int(m_o.group(1)), int(m_o.group(2))
        m_p = re.fullmatch(r"plc-(\d+)\+(\d+)x(\d+)\+(\d+)", self.arch)
        if m_p:
            p_n, l_n, k_n, c_n = int(m_p.group(1)), int(m_p.group(2)), int(m_p.group(3)), int(m_p.group(4))
            return "plc", p_n + l_n + c_n, k_n
        m_b = re.fullmatch(r"basis(\d+)-(\d+)", self.arch)
        if m_b:
            return "basis", int(m_b.group(1)), int(m_b.group(2))
        m_hh = re.fullmatch(r"hhash(\d+)-(\d+)", self.arch)
        if m_hh:
            return "hhash", int(m_hh.group(1)), int(m_hh.group(2))
        m_h = re.fullmatch(r"hash(\d+)-(\d+)", self.arch)
        if m_h:
            return "hash", int(m_h.group(1)), int(m_h.group(2))
        m_d = re.fullmatch(r"deep-(\d+)", self.arch)
        if m_d:
            return "untied", int(m_d.group(1)), 1
        raise ValueError(f"Unsupported arch: {self.arch!r}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def effective_depth(self) -> int:
        mtype, a, b = self.parse_arch()
        if mtype == "looped":
            return a * b
        if mtype == "plc":
            p_n, l_n, k_n, c_n = self.parse_plc()
            return p_n + l_n * k_n + c_n
        if mtype in ("basis", "hash", "hhash"):
            return b
        return a

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QAMazeLMConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class NoOpRotary(nn.Module):
    """Identity positional encoding for NoPE (No Positional Encoding) ablations."""

    def apply(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        grid_size: int | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return x


class Rotary1D(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 512, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)
        self._cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self.max_seq_len = max_seq_len

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        need = max(seq_len, self.max_seq_len)
        key = (need, device, dtype)
        if key not in self._cache:
            t = torch.arange(need, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self._inv_freq.to(device=device))
            self._cache[key] = (torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype))
        return self._cache[key]

    def apply(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        grid_size: int | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply 1D RoPE to x of shape (B, H, T, D_h).

        If pos_ids is provided (shape (T,) or (B, T) of long position indices),
        apply RoPE at those exact positions (torch.compile-friendly: uses cached max_seq_len).
        """
        if pos_ids is not None:
            cos, sin = self.get_cos_sin(self.max_seq_len, x.device, x.dtype)
            if pos_ids.ndim == 1:
                c = cos[pos_ids].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D_h/2)
                s = sin[pos_ids].unsqueeze(0).unsqueeze(0)
            else:
                c = cos[pos_ids].unsqueeze(1)               # (B, 1, T, D_h/2)
                s = sin[pos_ids].unsqueeze(1)
        else:
            T = x.shape[2]
            cos, sin = self.get_cos_sin(start_pos + T, x.device, x.dtype)
            c = cos[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, D_h/2)
            s = sin[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)


class Rotary3AxisRCT(nn.Module):
    """Orthogonal 3-Axis RoPE (r, c, t) for 2D-Maze-Prompt + 1D-Answer AR sequences.

    Splits head_dim (e.g. 32) into three orthogonal subspaces:
      - r axis: 12 dims (6 pairs) for grid row (header=-1, cells=0..g-1, sep/ans=0)
      - c axis: 12 dims (6 pairs) for grid col (header=0..H-1, cells=0..g-1, NL=g, sep/ans=0)
      - t axis:  8 dims (4 pairs) for answer step (prompt=0, <SEP>=1, a_1=2, ..., a_t=t+1)
    """

    def __init__(
        self,
        head_dim: int,
        prompt_format: str = "obs225",
        max_seq_len: int = 512,
        theta: float = 10000.0,
        default_grid_size: int = 15,
    ):
        super().__init__()
        if head_dim < 8 or head_dim % 4 != 0:
            raise ValueError(f"Rotary3AxisRCT requires head_dim >= 8 and divisible by 4, got {head_dim}")
        n_pairs = head_dim // 2
        pairs_t = max(2, n_pairs // 4)
        pairs_r = (n_pairs - pairs_t) // 2
        pairs_c = n_pairs - pairs_t - pairs_r
        self.dim_r = 2 * pairs_r
        self.dim_c = 2 * pairs_c
        self.dim_t = 2 * pairs_t
        self.head_dim = head_dim
        self.prompt_format = prompt_format
        self.header_len = 8 if prompt_format == "obs225" else 1
        self.max_seq_len = max_seq_len
        self.default_grid_size = default_grid_size

        inv_r = 1.0 / (theta ** (torch.arange(0, self.dim_r, 2).float() / self.dim_r))
        inv_c = 1.0 / (theta ** (torch.arange(0, self.dim_c, 2).float() / self.dim_c))
        inv_t = 1.0 / (theta ** (torch.arange(0, self.dim_t, 2).float() / self.dim_t))
        self.register_buffer("_inv_r", inv_r, persistent=False)
        self.register_buffer("_inv_c", inv_c, persistent=False)
        self.register_buffer("_inv_t", inv_t, persistent=False)
        self._cache: dict[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def get_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype, grid_size: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.default_grid_size if grid_size is None else grid_size
        need = max(seq_len, self.max_seq_len)
        key = (g, need, device, dtype)
        if key not in self._cache:
            H = self.header_len
            sep_pos = H + g * (g + 1)  # prompt_len - 1
            p = torch.arange(need, device=device, dtype=torch.long)

            r = torch.zeros(need, device=device, dtype=torch.float32)
            c = torch.zeros(need, device=device, dtype=torch.float32)
            t = torch.zeros(need, device=device, dtype=torch.float32)

            # Header: [0..H-1] -> (-1, 0..H-1, 0)
            h_end = min(H, need)
            r[:h_end] = -1.0
            c[:h_end] = p[:h_end].float()

            # Maze body: [H..sep_pos-1] -> (row, col, 0) where col==g is <NL>
            b_end = min(sep_pos, need)
            if b_end > H:
                idx = p[H:b_end] - H
                r[H:b_end] = (idx // (g + 1)).float()
                c[H:b_end] = (idx % (g + 1)).float()

            # <SEP> and Answer: [sep_pos..need-1] -> (0, 0, 1, 2, ...)
            if need > sep_pos:
                t[sep_pos:] = (p[sep_pos:] - sep_pos + 1).float()

            fr = torch.outer(r, self._inv_r.to(device=device))
            fc = torch.outer(c, self._inv_c.to(device=device))
            ft = torch.outer(t, self._inv_t.to(device=device))
            freqs = torch.cat([fr, fc, ft], dim=-1)  # (need, head_dim // 2)
            self._cache[key] = (torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype))
        return self._cache[key]

    def apply(
        self,
        x: torch.Tensor,
        start_pos: int = 0,
        grid_size: int | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply 3-axis (r, c, t) RoPE to x of shape (B, H, T, D_h)."""
        if pos_ids is not None:
            raise NotImplementedError("Custom pos_ids is only supported for rope_mode='1d'")
        T = x.shape[2]
        cos, sin = self.get_cos_sin(start_pos + T, x.device, x.dtype, grid_size=grid_size)
        c = cos[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)
        s = sin[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)
        x0, x1 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)


def _swiglu_hidden_dim(dim: int, multiple_of: int) -> int:
    h = int(2 * (4 * dim) / 3)
    return multiple_of * ((h + multiple_of - 1) // multiple_of)


class BasisMixingLinear(nn.Module):
    """Depth-axis shared basis linear layer: W_l = sum_{m=1..M} alpha_{l,m} * B_m."""

    def __init__(self, basis_pools: nn.ParameterDict, role_name: str, basis_rank: int):
        super().__init__()
        self.role_name = role_name
        self.basis_rank = basis_rank
        self._pool_ref: tuple[nn.ParameterDict] = (basis_pools,)
        alpha = torch.randn(basis_rank)
        alpha = alpha / (alpha.norm() + 1e-12)
        self.alpha = nn.Parameter(alpha)

    def materialized_weight(self) -> torch.Tensor:
        basis = self._pool_ref[0][self.role_name]  # (M, out_features, in_features)
        return torch.tensordot(self.alpha.to(dtype=basis.dtype), basis, dims=([0], [0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.materialized_weight())


class HashedDepthLinear(nn.Module):
    """Depth-axis weight-hashed linear layer (HashedNets-style across depth).

    All N layers share an M-matrix parameter pool `hash_pools[role_name]` of shape (M, out, in),
    but each layer draws a fixed, deterministic pseudo-independent weight matrix via a layer-specific
    bijective index permutation and Rademacher +/-1 sign mask:
        W_l[i, j] = sign_l[i, j] * pool_flat[perm_l[i, j]]
    Exact parameter budget parity with ouro-Mx(N/M) while destroying iterative operator tying.
    """

    def __init__(
        self,
        hash_pools: nn.ParameterDict,
        role_name: str,
        out_features: int,
        in_features: int,
        pool_mult: int,
        layer_idx: int,
        role_idx: int,
        hash_seed: int = 1337,
    ):
        super().__init__()
        self.role_name = role_name
        self.out_features = out_features
        self.in_features = in_features
        self._pool_ref: tuple[nn.ParameterDict] = (hash_pools,)

        gen = torch.Generator().manual_seed(int(hash_seed) + layer_idx * 1009 + role_idx * 97)
        n_elem = out_features * in_features
        pool_size = pool_mult * n_elem
        perm = torch.randperm(pool_size, generator=gen)[:n_elem].to(torch.int32).view(out_features, in_features)
        sign = (torch.randint(0, 2, (out_features, in_features), generator=gen, dtype=torch.int8) * 2 - 1)
        self.register_buffer("perm", perm, persistent=True)
        self.register_buffer("sign", sign, persistent=True)

    def materialized_weight(self) -> torch.Tensor:
        pool_flat = self._pool_ref[0][self.role_name].reshape(-1)
        w = pool_flat[self.perm.long()]
        return w * self.sign.to(dtype=w.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.materialized_weight())


class HeadHashedLinear(nn.Module):
    """Head-/neuron-aligned depth-hashed linear layer (exact match to 2D hhashM-N).

    Keeps each attention head (Q/K/V and O slice) and each FFN neuron group intact with zero sign
    flips and zero cross-coordinate scrambling, partitioning layers evenly across B shared buckets
    in a fixed random non-periodic order (exact iso-param with ouro-Bx(N/B) and basisB-N).
    """

    def __init__(self, hhash_pools: nn.ParameterDict, role_name: str, bucket_idx: torch.Tensor):
        super().__init__()
        self.role_name = role_name
        self._pool_ref: tuple[nn.ParameterDict] = (hhash_pools,)
        self.register_buffer("bucket_idx", bucket_idx.to(torch.uint8).contiguous(), persistent=True)

    def materialized_weight(self) -> torch.Tensor:
        pool = self._pool_ref[0][self.role_name]  # (B, out_features, in_features)
        return pool.gather(0, self.bucket_idx.long().unsqueeze(0)).squeeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.materialized_weight())


def _build_proj(
    in_features: int,
    out_features: int,
    role_name: str,
    role_idx: int,
    layer_idx: int,
    basis_pools: nn.ParameterDict | None = None,
    basis_rank: int = 0,
    hash_pools: nn.ParameterDict | None = None,
    hash_mult: int = 0,
    hhash_specs: dict[str, tuple[nn.ParameterDict, str, torch.Tensor]] | None = None,
    hash_seed: int = 1337,
) -> nn.Module:
    if basis_pools is not None and basis_rank > 0:
        return BasisMixingLinear(basis_pools, role_name, basis_rank)
    if hash_pools is not None and hash_mult > 0:
        return HashedDepthLinear(hash_pools, role_name, out_features, in_features, hash_mult, layer_idx, role_idx, hash_seed)
    if hhash_specs is not None:
        return HeadHashedLinear(*hhash_specs[role_name])
    return nn.Linear(in_features, out_features, bias=False)


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        rope: Rotary1D | Rotary3AxisRCT,
        layer_idx: int = 0,
        basis_pools: nn.ParameterDict | None = None,
        basis_rank: int = 0,
        hash_pools: nn.ParameterDict | None = None,
        hash_mult: int = 0,
        hhash_specs: dict[str, tuple[nn.ParameterDict, str, torch.Tensor]] | None = None,
        hash_seed: int = 1337,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.rope = rope
        self.qkv_proj = _build_proj(dim, 3 * dim, "qkv_proj", 0, layer_idx, basis_pools, basis_rank, hash_pools, hash_mult, hhash_specs, hash_seed)
        self.o_proj = _build_proj(dim, dim, "o_proj", 1, layer_idx, basis_pools, basis_rank, hash_pools, hash_mult, hhash_specs, hash_seed)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
        grid_size: int | None = None,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply(q, start_pos=start_pos, grid_size=grid_size, pos_ids=pos_ids)
        k = self.rope.apply(k, start_pos=start_pos, grid_size=grid_size, pos_ids=pos_ids)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            new_cache: tuple[torch.Tensor, torch.Tensor] | None = (k, v)
            if attn_mask is not None:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            else:
                # For T==1 decode, is_causal=False attends to all cached past keys 0..start_pos!
                out = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        else:
            new_cache = None
            if attn_mask is not None:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out), new_cache


class SwiGLU(nn.Module):
    def __init__(
        self,
        dim: int,
        multiple_of: int = 64,
        layer_idx: int = 0,
        basis_pools: nn.ParameterDict | None = None,
        basis_rank: int = 0,
        hash_pools: nn.ParameterDict | None = None,
        hash_mult: int = 0,
        hhash_specs: dict[str, tuple[nn.ParameterDict, str, torch.Tensor]] | None = None,
        hash_seed: int = 1337,
    ):
        super().__init__()
        h = _swiglu_hidden_dim(dim, multiple_of)
        self.w1_w2 = _build_proj(dim, 2 * h, "w1_w2", 2, layer_idx, basis_pools, basis_rank, hash_pools, hash_mult, hhash_specs, hash_seed)
        self.w3 = _build_proj(h, dim, "w3", 3, layer_idx, basis_pools, basis_rank, hash_pools, hash_mult, hhash_specs, hash_seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1, w2 = self.w1_w2(x).chunk(2, dim=-1)
        return self.w3(F.silu(w1) * w2)


class CausalBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_multiple_of: int,
        rope: Rotary1D | Rotary3AxisRCT,
        norm_eps: float = 1e-5,
        layer_idx: int = 0,
        basis_pools: nn.ParameterDict | None = None,
        basis_rank: int = 0,
        hash_pools: nn.ParameterDict | None = None,
        hash_mult: int = 0,
        hhash_specs: dict[str, tuple[nn.ParameterDict, str, torch.Tensor]] | None = None,
        hash_seed: int = 1337,
    ):
        super().__init__()
        self.attn_norm = nn.RMSNorm(dim, eps=norm_eps)
        self.attn = CausalSelfAttention(dim, n_heads, rope, layer_idx, basis_pools, basis_rank, hash_pools, hash_mult, hhash_specs, hash_seed)
        self.ffn_norm = nn.RMSNorm(dim, eps=norm_eps)
        self.ffn = SwiGLU(dim, multiple_of=ffn_multiple_of, layer_idx=layer_idx, basis_pools=basis_pools, basis_rank=basis_rank, hash_pools=hash_pools, hash_mult=hash_mult, hhash_specs=hhash_specs, hash_seed=hash_seed)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
        grid_size: int | None = None,
        pos_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        da, new_cache = self.attn(
            self.attn_norm(x),
            kv_cache=kv_cache,
            start_pos=start_pos,
            grid_size=grid_size,
            pos_ids=pos_ids,
            attn_mask=attn_mask,
        )
        x = x + da
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class QAMazeLM(nn.Module):
    """Unified 1D Causal QA Maze-LM supporting Looped (ouro-LxK), Basis (basisM-N), Hash (hashM-N), and Untied (deep-N)."""

    def __init__(self, cfg: QAMazeLMConfig):
        super().__init__()
        self.cfg = cfg
        self.mtype, a, b = cfg.parse_arch()
        self.n_phys_layers = b if self.mtype in ("basis", "hash", "hhash") else a
        self.K_max = b if self.mtype in ("looped", "plc") else 1
        if self.mtype == "plc":
            self.plc_P, self.plc_L, _, self.plc_C = cfg.parse_plc()
        else:
            self.plc_P, self.plc_L, self.plc_C = 0, 0, 0
        self.bus_dim = int(getattr(cfg, "bus_dim", 0))
        if self.bus_dim < 0:
            raise ValueError(f"bus_dim must be >= 0, got {self.bus_dim}")
        state_dim = self.bus_dim if self.bus_dim > 0 else cfg.dim
        self.state_dim = state_dim
        self.tok_emb = nn.Embedding(cfg.vocab_size, state_dim)
        if self.bus_dim > 0:
            self.bus_in: nn.Linear | None = nn.Linear(self.bus_dim, cfg.dim, bias=False)
            self.bus_out: nn.Linear | None = nn.Linear(cfg.dim, self.bus_dim, bias=False)
        else:
            self.bus_in = None
            self.bus_out = None
        if cfg.rope_mode == "1d":
            self.rope: Rotary1D | Rotary3AxisRCT | NoOpRotary = Rotary1D(
                cfg.head_dim, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta
            )
        elif cfg.rope_mode == "rct3d":
            self.rope = Rotary3AxisRCT(
                cfg.head_dim,
                prompt_format=cfg.prompt_format,
                max_seq_len=cfg.max_seq_len,
                theta=cfg.rope_theta,
                default_grid_size=cfg.default_grid_size,
            )
        elif cfg.rope_mode == "none":
            self.rope = NoOpRotary()
        else:
            raise ValueError(f"Unsupported rope_mode: {cfg.rope_mode!r}")
        if cfg.wall_mode not in ("global", "static_wall", "no_wall_kv"):
            raise ValueError(f"Unsupported wall_mode: {cfg.wall_mode!r}")
        self.wall_mode = cfg.wall_mode
        self.header_len = 8 if cfg.prompt_format == "obs225" else 1

        hidden_dim = _swiglu_hidden_dim(cfg.dim, cfg.ffn_multiple_of)
        role_shapes = (
            ("qkv_proj", cfg.dim, 3 * cfg.dim),
            ("o_proj", cfg.dim, cfg.dim),
            ("w1_w2", cfg.dim, 2 * hidden_dim),
            ("w3", hidden_dim, cfg.dim),
        )
        basis_pools: nn.ParameterDict | None = None
        basis_rank = 0
        hash_pools: nn.ParameterDict | None = None
        hash_mult = 0
        per_layer_hhash: list[dict[str, tuple[nn.ParameterDict, str, torch.Tensor]] | None] = [None] * self.n_phys_layers
        if self.mtype == "basis":
            basis_rank = a
            basis_pools = nn.ParameterDict()
            for role_name, inf, outf in role_shapes:
                pool = nn.Parameter(torch.empty(basis_rank, outf, inf))
                bound = 1.0 / math.sqrt(inf)
                nn.init.uniform_(pool, -bound, bound)
                basis_pools[role_name] = pool
            self.basis_pools = basis_pools
        elif self.mtype == "hash":
            hash_mult = a
            hash_pools = nn.ParameterDict()
            for role_name, inf, outf in role_shapes:
                pool = nn.Parameter(torch.empty(hash_mult, outf, inf))
                bound = 1.0 / math.sqrt(inf)
                nn.init.uniform_(pool, -bound, bound)
                hash_pools[role_name] = pool
            self.hash_pools = hash_pools
        elif self.mtype == "hhash":
            hash_buckets = a
            n_layers = self.n_phys_layers
            self.hhash_pools = nn.ParameterDict()
            per_layer_hhash = [{} for _ in range(n_layers)]
            g = torch.Generator(device="cpu").manual_seed(int(cfg.hash_seed))
            for role_name, inf, outf in role_shapes:
                pool = nn.Parameter(torch.empty(hash_buckets, outf, inf))
                bound = 1.0 / math.sqrt(inf)
                nn.init.uniform_(pool, -bound, bound)
                self.hhash_pools[role_name] = pool
                n_groups = math.gcd(hidden_dim, cfg.n_heads) if role_name in ("w1_w2", "w3") else cfg.n_heads
                if cfg.layer_shuffle and cfg.layer_shuffle_mode == "comp_loop2":
                    if hash_buckets != 2 or (n_layers % 2 != 0):
                        raise ValueError(f"comp_loop2 requires hash_buckets==2 and even n_layers, got B={hash_buckets}, N={n_layers}")
                    n_pairs = n_layers // 2
                    hb_even = torch.randint(0, 2, (n_pairs, n_groups), generator=g, dtype=torch.uint8)
                    hb = torch.stack([hb_even, 1 - hb_even], dim=1).reshape(n_layers, n_groups).contiguous()
                elif cfg.hhash_balanced and (n_layers % hash_buckets == 0):
                    n_win = n_layers // hash_buckets
                    keys = torch.rand(n_win, hash_buckets, n_groups, generator=g)
                    hb = keys.argsort(dim=1).reshape(n_layers, n_groups).to(torch.uint8)
                else:
                    keys = torch.rand(n_layers, n_groups, generator=g)
                    hb = (keys.argsort(dim=0) % hash_buckets).to(torch.uint8)
                if role_name == "qkv_proj":
                    hd = cfg.dim // cfg.n_heads
                    b_ids = hb.view(n_layers, 1, cfg.n_heads, 1, 1).expand(n_layers, 3, cfg.n_heads, hd, inf).reshape(n_layers, outf, inf).contiguous()
                elif role_name == "o_proj":
                    hd = cfg.dim // cfg.n_heads
                    b_ids = hb.view(n_layers, 1, cfg.n_heads, 1).expand(n_layers, outf, cfg.n_heads, hd).reshape(n_layers, outf, inf).contiguous()
                elif role_name == "w1_w2":
                    gsz = hidden_dim // n_groups
                    b_ids = hb.view(n_layers, 1, n_groups, 1, 1).expand(n_layers, 2, n_groups, gsz, inf).reshape(n_layers, outf, inf).contiguous()
                else:  # "w3"
                    gsz = hidden_dim // n_groups
                    b_ids = hb.view(n_layers, 1, n_groups, 1).expand(n_layers, outf, n_groups, gsz).reshape(n_layers, outf, inf).contiguous()
                for li in range(n_layers):
                    assert per_layer_hhash[li] is not None
                    per_layer_hhash[li][role_name] = (self.hhash_pools, role_name, b_ids[li])

        self.layers = nn.ModuleList(
            [
                CausalBlock(
                    cfg.dim,
                    cfg.n_heads,
                    cfg.ffn_multiple_of,
                    self.rope,
                    cfg.norm_eps,
                    layer_idx=li,
                    basis_pools=basis_pools,
                    basis_rank=basis_rank,
                    hash_pools=hash_pools,
                    hash_mult=hash_mult,
                    hhash_specs=per_layer_hhash[li],
                    hash_seed=cfg.hash_seed,
                )
                for li in range(self.n_phys_layers)
            ]
        )
        self.norm = nn.RMSNorm(state_dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(state_dim, cfg.vocab_size, bias=False)
        if cfg.aux_coord_head:
            self.aux_row_head: nn.Linear | None = nn.Linear(state_dim, MAX_COORD, bias=False)
            self.aux_col_head: nn.Linear | None = nn.Linear(state_dim, MAX_COORD, bias=False)
        else:
            self.aux_row_head = None
            self.aux_col_head = None
        if cfg.zero_init:
            if self.mtype == "basis":
                nn.init.zeros_(self.basis_pools["o_proj"])
                nn.init.zeros_(self.basis_pools["w3"])
            elif self.mtype == "hash":
                nn.init.zeros_(self.hash_pools["o_proj"])
                nn.init.zeros_(self.hash_pools["w3"])
            elif self.mtype == "hhash":
                nn.init.zeros_(self.hhash_pools["o_proj"])
                nn.init.zeros_(self.hhash_pools["w3"])
            else:
                for blk in self.layers:
                    nn.init.zeros_(blk.attn.o_proj.weight)
                    nn.init.zeros_(blk.ffn.w3.weight)

    def _sep_pos(self, grid_size: int | None = None) -> int:
        g = self.cfg.default_grid_size if grid_size is None else grid_size
        return self.header_len + g * (g + 1)

    def _build_no_wall_kv_mask(self, tokens: torch.Tensor, grid_size: int | None = None) -> torch.Tensor:
        """Boolean causal mask (B, 1, T, T) where q >= sep_pos (<SEP> and answers) cannot attend to WALL_ID keys."""
        B, T = tokens.shape
        device = tokens.device
        sep_pos = self._sep_pos(grid_size)
        q_idx = torch.arange(T, device=device)
        causal = q_idx[None, :] <= q_idx[:, None]  # (T, T)
        is_decode_q = (q_idx >= sep_pos)[None, None, :, None]  # (1, 1, T, 1)
        is_wall_k = (tokens == WALL_ID)[:, None, None, :]       # (B, 1, 1, T)
        return causal[None, None, :, :] & ~(is_decode_q & is_wall_k)

    def _layer_schedule(self, K: int | None = None, allow_shuffle: bool = False) -> list[int]:
        if self.mtype == "looped":
            k_use = self.K_max if K is None else K
            return [li for _ in range(k_use) for li in range(self.n_phys_layers)]
        if self.mtype == "plc":
            k_use = self.K_max if K is None else K
            pre = list(range(self.plc_P))
            core = [self.plc_P + li for _ in range(k_use) for li in range(self.plc_L)]
            coda = list(range(self.plc_P + self.plc_L, self.n_phys_layers))
            return pre + core + coda
        if self.mtype == "hhash" and self.cfg.layer_shuffle and self.cfg.layer_shuffle_mode == "comp_loop2":
            n_pairs = self.n_phys_layers // 2
            k_use = n_pairs if K is None else K
            if allow_shuffle and self.training:
                p = int(torch.randint(0, n_pairs, (1,)).item())
                flip = int(torch.randint(0, 2, (1,)).item())
                pair = [2 * p + 1, 2 * p] if flip else [2 * p, 2 * p + 1]
                return pair * k_use
            return [0, 1] * k_use
        if allow_shuffle and self.training and self.cfg.layer_shuffle and self.mtype in ("untied", "basis", "hash", "hhash"):
            g = int(self.cfg.layer_shuffle_group)
            n_groups = self.n_phys_layers // g
            if self.cfg.layer_shuffle_mode == "chunk":
                g_perm = torch.randperm(n_groups).tolist()
                return [gi * g + off for gi in g_perm for off in range(g)]
            order: list[int] = []
            for gi in range(n_groups):
                p = torch.randperm(g).tolist()
                order.extend(gi * g + off for off in p)
            return order
        return list(range(self.n_phys_layers))

    def forward(
        self,
        tokens: torch.Tensor,
        K: int | None = None,
        grid_size: int | None = None,
        pos_ids: torch.Tensor | None = None,
        return_aux: bool = False,
        layer_order: list[int] | tuple[int, ...] | None = None,
        return_exit_layers: tuple[int, ...] | None = None,
    ) -> Any:
        """Full causal forward pass (training / teacher-forced eval)."""
        x = self.tok_emb(tokens)
        static_wall = self.wall_mode == "static_wall"
        if static_wall:
            e0 = x
            is_wall = (tokens == WALL_ID).unsqueeze(-1)
        attn_mask = self._build_no_wall_kv_mask(tokens, grid_size=grid_size) if self.wall_mode == "no_wall_kv" else None
        sched = list(layer_order) if layer_order is not None else self._layer_schedule(K, allow_shuffle=True)
        exit_set = set(return_exit_layers) if return_exit_layers else None
        exit_hs: list[torch.Tensor] = []
        for l_idx, li in enumerate(sched, start=1):
            blk = self.layers[li]
            if self.bus_dim > 0:
                assert self.bus_in is not None and self.bus_out is not None
                x_in = self.bus_in(x)
                x_out, _ = blk(x_in, kv_cache=None, start_pos=0, grid_size=grid_size, pos_ids=pos_ids, attn_mask=attn_mask)
                x = x + self.bus_out(x_out - x_in)
            else:
                x, _ = blk(x, kv_cache=None, start_pos=0, grid_size=grid_size, pos_ids=pos_ids, attn_mask=attn_mask)
            if static_wall:
                x = torch.where(is_wall, e0, x)
            if exit_set is not None and l_idx in exit_set:
                exit_hs.append(x)
        h = self.norm(x)
        logits = self.lm_head(h)
        if return_exit_layers:
            return logits, tuple(exit_hs)
        if return_aux:
            assert self.aux_row_head is not None and self.aux_col_head is not None, "aux_coord_head is not enabled"
            return logits, self.aux_row_head(h), self.aux_col_head(h)
        return logits

    @torch.no_grad()
    def forward_cached(
        self,
        tokens: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        start_pos: int = 0,
        K: int | None = None,
        grid_size: int | None = None,
        prompt_wall_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> tuple[Any, ...]:
        """Exact per-virtual-layer KV-cached forward pass (prefill or T=1 decode)."""
        x = self.tok_emb(tokens)
        B, T, _ = x.shape
        static_wall = self.wall_mode == "static_wall"
        if static_wall:
            e0 = x
            is_wall = (tokens == WALL_ID).unsqueeze(-1)
        sched = self._layer_schedule(K)
        n_v = len(sched)
        if kv_caches is None:
            kv_caches = [None] * n_v

        prefill_mask: torch.Tensor | None = None
        decode_mask: torch.Tensor | None = None
        if self.wall_mode == "no_wall_kv":
            if kv_caches[0] is None:
                prefill_mask = self._build_no_wall_kv_mask(tokens, grid_size=grid_size)
            elif prompt_wall_mask is not None:
                T_k = kv_caches[0][0].shape[2] + T
                P = prompt_wall_mask.shape[1]
                decode_mask = torch.ones((B, 1, T, T_k), device=x.device, dtype=torch.bool)
                decode_mask[:, 0, :, :P] = ~prompt_wall_mask.unsqueeze(1)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for v_idx, li in enumerate(sched):
            blk = self.layers[li]
            # For prefill (kv_caches[v_idx] is None), pass empty cache sentinel via manual path
            if kv_caches[v_idx] is None:
                if self.bus_dim > 0:
                    assert self.bus_in is not None and self.bus_out is not None
                    x_in = self.bus_in(x)
                    x_cur = x_in
                else:
                    x_in = None
                    x_cur = x
                h_in = blk.attn_norm(x_cur)
                _, _, D = h_in.shape
                q, k, v = blk.attn.qkv_proj(h_in).chunk(3, dim=-1)
                q = blk.attn.rope.apply(
                    q.view(B, T, blk.attn.n_heads, blk.attn.head_dim).transpose(1, 2),
                    start_pos,
                    grid_size=grid_size,
                )
                k = blk.attn.rope.apply(
                    k.view(B, T, blk.attn.n_heads, blk.attn.head_dim).transpose(1, 2),
                    start_pos,
                    grid_size=grid_size,
                )
                v = v.view(B, T, blk.attn.n_heads, blk.attn.head_dim).transpose(1, 2)
                if prefill_mask is not None:
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=prefill_mask, is_causal=False)
                else:
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
                out = out.transpose(1, 2).contiguous().view(B, T, D)
                x_cur = x_cur + blk.attn.o_proj(out)
                x_cur = x_cur + blk.ffn(blk.ffn_norm(x_cur))
                if x_in is not None:
                    assert self.bus_out is not None
                    x = x + self.bus_out(x_cur - x_in)
                else:
                    x = x_cur
                if static_wall:
                    x = torch.where(is_wall, e0, x)
                new_caches.append((k, v))
            else:
                if self.bus_dim > 0:
                    assert self.bus_in is not None and self.bus_out is not None
                    x_in = self.bus_in(x)
                    x_out, nc = blk(
                        x_in, kv_cache=kv_caches[v_idx], start_pos=start_pos, grid_size=grid_size, attn_mask=decode_mask
                    )
                    x = x + self.bus_out(x_out - x_in)
                else:
                    x, nc = blk(
                        x, kv_cache=kv_caches[v_idx], start_pos=start_pos, grid_size=grid_size, attn_mask=decode_mask
                    )
                if static_wall:
                    x = torch.where(is_wall, e0, x)
                assert nc is not None
                new_caches.append(nc)
        h = self.norm(x)
        logits = self.lm_head(h)
        if return_aux:
            assert self.aux_row_head is not None and self.aux_col_head is not None, "aux_coord_head is not enabled"
            return logits, new_caches, self.aux_row_head(h), self.aux_col_head(h)
        return logits, new_caches


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def encode_maze_prompt(grid_1d: np.ndarray, g: int, prompt_format: str = "ascii") -> np.ndarray:
    """Encode flattened G*G grid (0=W,1=F,2=S,3=G) into prompt tokens ending with <SEP>."""
    if prompt_format == "ascii":
        g2 = CELL_TO_VOCAB[grid_1d.reshape(g, g)]  # (G, G)
        nl_col = np.full((g, 1), NL_ID, dtype=np.uint8)
        body = np.concatenate([g2, nl_col], axis=1).reshape(-1)  # G*(G+1)
        out = np.empty(1 + len(body) + 1, dtype=np.uint8)
        out[0] = BOS_ID
        out[1:-1] = body
        out[-1] = SEP_ID
        return out
    if prompt_format == "obs225":
        if g > MAX_COORD:
            raise ValueError(f"Grid size {g} exceeds MAX_COORD={MAX_COORD}")
        g2 = grid_1d.reshape(g, g)
        sr, sc = map(int, np.argwhere(g2 == 2)[0])
        gr, gc = map(int, np.argwhere(g2 == 3)[0])
        open_mask = g2 != 0
        obs_bits = np.zeros((g, g), dtype=np.uint8)
        obs_bits[1:, :] |= open_mask[:-1, :].astype(np.uint8) << 0   # Up
        obs_bits[:-1, :] |= open_mask[1:, :].astype(np.uint8) << 1   # Down
        obs_bits[:, 1:] |= open_mask[:, :-1].astype(np.uint8) << 2   # Left
        obs_bits[:, :-1] |= open_mask[:, 1:].astype(np.uint8) << 3   # Right
        cell_toks = np.where(open_mask, OBS_BASE + obs_bits, WALL_ID).astype(np.uint8)
        nl_col = np.full((g, 1), NL_ID, dtype=np.uint8)
        body = np.concatenate([cell_toks, nl_col], axis=1).reshape(-1)  # G*(G+1)
        out = np.empty(8 + len(body) + 1, dtype=np.uint8)
        out[0] = BOS_ID
        out[1] = START_ID
        out[2] = COORD_BASE + sr
        out[3] = COORD_BASE + sc
        out[4] = GOAL_ID
        out[5] = COORD_BASE + gr
        out[6] = COORD_BASE + gc
        out[7] = NL_ID
        out[8:-1] = body
        out[-1] = SEP_ID
        return out
    raise ValueError(f"Unsupported prompt_format: {prompt_format!r}")


def extract_shortest_path(
    grid_1d: np.ndarray, target_1d: np.ndarray, g: int, expected_len: int
) -> tuple[list[tuple[int, int]], list[int]]:
    """Deterministically reconstruct both cell coords [(r_0,c_0)..(r_d,c_d)] and actions [a_1..a_d]."""
    g2 = grid_1d.reshape(g, g)
    y2 = target_1d.reshape(g, g)
    s_pos = tuple(map(int, np.argwhere(g2 == 2)[0]))
    g_pos = tuple(map(int, np.argwhere(g2 == 3)[0]))

    parent: dict[tuple[int, int], tuple[int, int] | None] = {s_pos: None}
    q = deque([s_pos])
    while q:
        r, c = q.popleft()
        if (r, c) == g_pos:
            break
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < g and 0 <= nc < g and y2[nr, nc] == 1 and (nr, nc) not in parent:
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))

    assert g_pos in parent, "Goal unreachable along target==1 mask!"
    coords: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = g_pos
    while cur is not None:
        coords.append(cur)
        cur = parent[cur]
    coords.reverse()
    acts = [DELTA_TO_ACT[(coords[i + 1][0] - coords[i][0], coords[i + 1][1] - coords[i][1])] for i in range(len(coords) - 1)]
    assert len(acts) == expected_len, f"Expected path len {expected_len}, got {len(acts)}"
    return coords, acts


def extract_shortest_actions(grid_1d: np.ndarray, target_1d: np.ndarray, g: int, expected_len: int) -> list[int]:
    """Deterministically reconstruct the unique S->G shortest action sequence from target==1 mask."""
    _, acts = extract_shortest_path(grid_1d, target_1d, g, expected_len)
    return acts


def convert_maze_split_to_qa(
    tokens: torch.Tensor,
    targets: torch.Tensor,
    path_lengths: torch.Tensor,
    g: int,
    max_seq_len: int | None = None,
    prompt_format: str = "ascii",
    answer_format: str = "action",
    include_coords: bool = False,
) -> dict[str, Any]:
    """Convert a MazeSplit (from maze15_master_100k.pt) into padded QA token sequences.

    answer_format:
      - 'action'    : a_1 a_2 ... a_d <EOS>                                        (len = d + 1)
      - 'coord_cot' : r_0 c_0 a_1 r_1 c_1 a_2 ... r_{d-1} c_{d-1} a_d r_d c_d <EOS> (len = 3*d + 3)

    When include_coords=True (for action + aux_coord_head), also returns uint8 arrays
    coord_rows / coord_cols of shape (N, seq_len) aligned with seqs[:, 1:] so that
    position prompt_len + k stores current agent coordinate (r_k, c_k) right before a_{k+1} (or EOS at k=d),
    and COORD_IGNORE_U8 (255) elsewhere.
    """
    if answer_format not in ("action", "coord_cot"):
        raise ValueError(f"Unsupported answer_format: {answer_format!r}")
    if (answer_format == "coord_cot" or include_coords) and g > MAX_COORD:
        raise ValueError(f"Grid size {g} exceeds MAX_COORD={MAX_COORD}")
    if include_coords and answer_format != "action":
        raise ValueError("include_coords=True is only supported for answer_format='action'")

    tok_np = tokens.numpy()
    tgt_np = targets.numpy()
    plen_np = path_lengths.numpy()
    N = len(tok_np)
    prompt_len = (1 if prompt_format == "ascii" else 8) + g * (g + 1) + 1
    max_d = int(plen_np.max())
    need_ans = (3 * max_d + 3) if answer_format == "coord_cot" else (max_d + 1)
    seq_len = max_seq_len if max_seq_len is not None else (prompt_len + need_ans)

    seqs = np.full((N, seq_len), PAD_ID, dtype=np.uint8)
    coord_rows = np.full((N, seq_len), COORD_IGNORE_U8, dtype=np.uint8) if include_coords else None
    coord_cols = np.full((N, seq_len), COORD_IGNORE_U8, dtype=np.uint8) if include_coords else None
    for i in range(N):
        p = encode_maze_prompt(tok_np[i], g, prompt_format=prompt_format)
        coords, acts = extract_shortest_path(tok_np[i], tgt_np[i], g, int(plen_np[i]))
        seqs[i, :prompt_len] = p
        d = len(acts)
        if answer_format == "action":
            seqs[i, prompt_len : prompt_len + d] = acts
            seqs[i, prompt_len + d] = EOS_ID
            if include_coords:
                assert coord_rows is not None and coord_cols is not None
                for k, (rr, cc) in enumerate(coords):
                    coord_rows[i, prompt_len + k] = rr
                    coord_cols[i, prompt_len + k] = cc
        else:
            ans_toks = np.empty(3 * d + 3, dtype=np.uint8)
            for k in range(d):
                ans_toks[3 * k] = COORD_BASE + coords[k][0]
                ans_toks[3 * k + 1] = COORD_BASE + coords[k][1]
                ans_toks[3 * k + 2] = acts[k]
            ans_toks[3 * d] = COORD_BASE + coords[d][0]
            ans_toks[3 * d + 1] = COORD_BASE + coords[d][1]
            ans_toks[3 * d + 2] = EOS_ID
            seqs[i, prompt_len : prompt_len + len(ans_toks)] = ans_toks

    out_dict: dict[str, Any] = {
        "seqs": torch.from_numpy(seqs),
        "raw_grids": tokens.clone(),
        "path_lengths": path_lengths.clone(),
        "grid_size": g,
        "prompt_len": prompt_len,
        "prompt_format": prompt_format,
        "answer_format": answer_format,
    }
    if include_coords:
        assert coord_rows is not None and coord_cols is not None
        out_dict["coord_rows"] = torch.from_numpy(coord_rows)
        out_dict["coord_cols"] = torch.from_numpy(coord_cols)
    return out_dict


def simulate_qa_rollout_detailed(
    grid_1d: np.ndarray,
    g: int,
    pred_tokens: list[int],
    shortest_len: int,
    answer_format: str = "action",
    aux_rows: list[int] | None = None,
    aux_cols: list[int] | None = None,
) -> tuple[str, int, int]:
    """Replay generated tokens on the actual G x G maze.

    Returns (outcome, coord_correct_pairs, coord_total_pairs).
    For answer_format='action' without aux coords, coord counts are (0, 0).
    When aux_rows/aux_cols are supplied (aux_coord_head), checks (aux_rows[t], aux_cols[t]) == (r, c)
    at every decode step t right before applying pred_tokens[t].
    For answer_format='coord_cot', expects repeating triples (COORD_r, COORD_c, ACT|EOS) and
    tracks how accurately the emitted (r, c) matches the true simulator coordinate at every step.
    """
    g2 = grid_1d.reshape(g, g)
    sr, sc = map(int, np.argwhere(g2 == 2)[0])
    gr, gc = map(int, np.argwhere(g2 == 3)[0])
    r, c = sr, sc
    steps = 0

    if answer_format == "action":
        coord_ok = 0
        coord_tot = 0
        has_aux = (aux_rows is not None) and (aux_cols is not None)
        for t, tok in enumerate(pred_tokens):
            if has_aux:
                assert aux_rows is not None and aux_cols is not None
                coord_tot += 1
                if aux_rows[t] == r and aux_cols[t] == c:
                    coord_ok += 1
            if tok == EOS_ID:
                if (r, c) == (gr, gc):
                    return ("exact_shortest" if steps == shortest_len else "valid_suboptimal"), coord_ok, coord_tot
                return "wrong_stop", coord_ok, coord_tot
            delta = ACT_TO_DELTA.get(tok)
            if delta is None:
                return "invalid_tok", coord_ok, coord_tot
            nr, nc = r + delta[0], c + delta[1]
            if not (0 <= nr < g and 0 <= nc < g) or g2[nr, nc] == 0:
                return "wall_hit", coord_ok, coord_tot
            r, c = nr, nc
            steps += 1
        return "timeout", coord_ok, coord_tot

    if answer_format == "coord_cot":
        coord_ok = 0
        coord_tot = 0
        n_tok = len(pred_tokens)
        pos = 0
        while pos < n_tok:
            if pos + 2 >= n_tok:
                return "timeout", coord_ok, coord_tot
            tr, tc, tact = pred_tokens[pos], pred_tokens[pos + 1], pred_tokens[pos + 2]
            pos += 3
            pr = tr - COORD_BASE
            pc = tc - COORD_BASE
            if not (0 <= pr < g and 0 <= pc < g):
                return "invalid_tok", coord_ok, coord_tot
            coord_tot += 1
            if (pr, pc) == (r, c):
                coord_ok += 1
            if tact == EOS_ID:
                if (r, c) == (gr, gc):
                    return ("exact_shortest" if steps == shortest_len else "valid_suboptimal"), coord_ok, coord_tot
                return "wrong_stop", coord_ok, coord_tot
            delta = ACT_TO_DELTA.get(tact)
            if delta is None:
                return "invalid_tok", coord_ok, coord_tot
            nr, nc = r + delta[0], c + delta[1]
            if not (0 <= nr < g and 0 <= nc < g) or g2[nr, nc] == 0:
                return "wall_hit", coord_ok, coord_tot
            r, c = nr, nc
            steps += 1
        return "timeout", coord_ok, coord_tot

    raise ValueError(f"Unsupported answer_format: {answer_format!r}")


def simulate_qa_rollout(
    grid_1d: np.ndarray,
    g: int,
    pred_tokens: list[int],
    shortest_len: int,
    answer_format: str = "action",
) -> str:
    """Replay generated tokens on the actual G x G maze and classify outcome into 6 exact buckets."""
    outcome, _, _ = simulate_qa_rollout_detailed(grid_1d, g, pred_tokens, shortest_len, answer_format=answer_format)
    return outcome


@torch.no_grad()
def evaluate_qa_teacher_forced(
    model: nn.Module,
    qa_split: dict[str, Any],
    device: torch.device,
    n_eval: int | None = None,
    batch_size: int = 256,
    use_bf16: bool = True,
    K: int | None = None,
) -> dict[str, float]:
    """Compute exact answer-only CE loss, token accuracy, and first-action accuracy (plus coord/act split for coord_cot)."""
    raw_model = getattr(model, "_orig_mod", model)
    was_train = model.training
    model.eval()
    seqs = qa_split["seqs"]
    N = len(seqs) if n_eval is None else min(n_eval, len(seqs))
    plen = qa_split["prompt_len"]
    g = qa_split["grid_size"]
    ans_fmt = qa_split.get("answer_format", getattr(raw_model.cfg, "answer_format", "action"))
    use_aux = bool(getattr(raw_model.cfg, "aux_coord_head", False)) and ("coord_rows" in qa_split)
    use_raw = (K is not None) or (g != raw_model.cfg.default_grid_size)
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()

    loss_sum = 0.0
    tok_cnt = 0
    tok_ok = 0
    first_ok = 0
    exact_tf = 0
    coord_cnt = 0
    coord_ok = 0
    act_cnt = 0
    act_ok = 0
    aux_loss_sum = 0.0
    aux_cnt = 0
    aux_pair_ok = 0
    aux_row_ok = 0
    aux_col_ok = 0
    first_act_idx = (plen - 1 + 2) if ans_fmt == "coord_cot" else (plen - 1)

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        sb = seqs[st:en].to(device, dtype=torch.long)
        x_in = sb[:, :-1]
        y_tgt = sb[:, 1:].clone()
        y_tgt[:, : plen - 1] = -100
        y_tgt[y_tgt == PAD_ID] = -100

        with ctx:
            if use_aux:
                out_t = raw_model(x_in, K=K, grid_size=g, return_aux=True) if use_raw else model(x_in, return_aux=True)
                logits, r_logits, c_logits = out_t
            else:
                logits = raw_model(x_in, K=K, grid_size=g) if use_raw else model(x_in)
                r_logits = c_logits = None
            loss_b = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_tgt.reshape(-1), ignore_index=-100, reduction="sum")

        valid = y_tgt != -100
        preds = logits.argmax(dim=-1)
        loss_sum += float(loss_b.item())
        tok_cnt += int(valid.sum().item())
        tok_ok += int(((preds == y_tgt) & valid).sum().item())
        first_ok += int((preds[:, first_act_idx] == y_tgt[:, first_act_idx]).sum().item())
        exact_tf += int(((preds == y_tgt) | (~valid)).all(dim=-1).sum().item())

        if use_aux:
            assert r_logits is not None and c_logits is not None
            r_tgt = qa_split["coord_rows"][st:en, 1:].to(device, dtype=torch.long)
            c_tgt = qa_split["coord_cols"][st:en, 1:].to(device, dtype=torch.long)
            r_tgt[r_tgt == COORD_IGNORE_U8] = -100
            c_tgt[c_tgt == COORD_IGNORE_U8] = -100
            r_loss = F.cross_entropy(r_logits.reshape(-1, MAX_COORD), r_tgt.reshape(-1), ignore_index=-100, reduction="sum")
            c_loss = F.cross_entropy(c_logits.reshape(-1, MAX_COORD), c_tgt.reshape(-1), ignore_index=-100, reduction="sum")
            v_aux = r_tgt != -100
            pr = r_logits.argmax(dim=-1)
            pc = c_logits.argmax(dim=-1)
            aux_loss_sum += 0.5 * float((r_loss + c_loss).item())
            aux_cnt += int(v_aux.sum().item())
            aux_row_ok += int(((pr == r_tgt) & v_aux).sum().item())
            aux_col_ok += int(((pc == c_tgt) & v_aux).sum().item())
            aux_pair_ok += int(((pr == r_tgt) & (pc == c_tgt) & v_aux).sum().item())

        if ans_fmt == "coord_cot":
            T_ans = y_tgt.shape[1] - (plen - 1)
            rel = torch.arange(T_ans, device=device) % 3
            is_act_pos = (rel == 2).unsqueeze(0)
            is_coord_pos = (rel != 2).unsqueeze(0)
            v_ans = valid[:, plen - 1 :]
            ok_ans = (preds[:, plen - 1 :] == y_tgt[:, plen - 1 :]) & v_ans
            coord_cnt += int((v_ans & is_coord_pos).sum().item())
            coord_ok += int((ok_ans & is_coord_pos).sum().item())
            act_cnt += int((v_ans & is_act_pos).sum().item())
            act_ok += int((ok_ans & is_act_pos).sum().item())

    if was_train:
        model.train()

    out = {
        "n": N,
        "val_ans_loss": round(loss_sum / max(1, tok_cnt), 5),
        "tf_tok_acc": round(tok_ok / max(1, tok_cnt) * 100.0, 2),
        "first_step_acc": round(first_ok / max(1, N) * 100.0, 2),
        "tf_exact_acc": round(exact_tf / max(1, N) * 100.0, 2),
    }
    if ans_fmt == "coord_cot":
        out["tf_coord_acc"] = round(coord_ok / max(1, coord_cnt) * 100.0, 2)
        out["tf_act_acc"] = round(act_ok / max(1, act_cnt) * 100.0, 2)
    if use_aux:
        out["val_aux_coord_loss"] = round(aux_loss_sum / max(1, aux_cnt), 5)
        out["tf_aux_coord_acc"] = round(aux_pair_ok / max(1, aux_cnt) * 100.0, 2)
        out["tf_aux_row_acc"] = round(aux_row_ok / max(1, aux_cnt) * 100.0, 2)
        out["tf_aux_col_acc"] = round(aux_col_ok / max(1, aux_cnt) * 100.0, 2)
    return out


@torch.no_grad()
def evaluate_qa_rollout(
    model: nn.Module,
    qa_split: dict[str, Any],
    device: torch.device,
    n_eval: int = 512,
    batch_size: int = 256,
    max_new_tokens: int | None = None,
    use_bf16: bool = True,
    K: int | None = None,
) -> dict[str, Any]:
    """Fast exact KV-cached greedy rollout evaluated on the actual maze simulator."""
    raw_model: QAMazeLM = getattr(model, "_orig_mod", model)
    was_train = raw_model.training
    raw_model.eval()
    seqs = qa_split["seqs"]
    grids = qa_split["raw_grids"].numpy()
    plens = qa_split["path_lengths"].numpy()
    g = qa_split["grid_size"]
    plen = qa_split["prompt_len"]
    ans_fmt = qa_split.get("answer_format", getattr(raw_model.cfg, "answer_format", "action"))
    use_aux = bool(getattr(raw_model.cfg, "aux_coord_head", False)) and (ans_fmt == "action")
    N = min(n_eval, len(seqs))
    if max_new_tokens is None:
        max_steps = int(plens[:N].max()) + 16
        max_new_tokens = (3 * max_steps + 3) if ans_fmt == "coord_cot" else max_steps
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()

    counts = {
        "exact_shortest": 0,
        "valid_suboptimal": 0,
        "wall_hit": 0,
        "wrong_stop": 0,
        "invalid_tok": 0,
        "timeout": 0,
    }
    coord_ok_sum = 0
    coord_tot_sum = 0
    coord_exact_mazes = 0

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        B = en - st
        prompt = seqs[st:en, :plen].to(device, dtype=torch.long)  # ends with <SEP>
        gen = torch.full((B, max_new_tokens), PAD_ID, dtype=torch.long, device=device)
        aux_r_gen = torch.zeros((B, max_new_tokens), dtype=torch.long, device=device) if use_aux else None
        aux_c_gen = torch.zeros((B, max_new_tokens), dtype=torch.long, device=device) if use_aux else None
        done = torch.zeros(B, dtype=torch.bool, device=device)

        with ctx:
            p_wall = (prompt == WALL_ID) if raw_model.wall_mode == "no_wall_kv" else None
            if use_aux:
                logits, caches, r_log, c_log = raw_model.forward_cached(
                    prompt, kv_caches=None, start_pos=0, K=K, grid_size=g, prompt_wall_mask=p_wall, return_aux=True
                )
                assert aux_r_gen is not None and aux_c_gen is not None
                aux_r_gen[:, 0] = r_log[:, -1].argmax(dim=-1)
                aux_c_gen[:, 0] = c_log[:, -1].argmax(dim=-1)
            else:
                logits, caches = raw_model.forward_cached(
                    prompt, kv_caches=None, start_pos=0, K=K, grid_size=g, prompt_wall_mask=p_wall
                )
            next_tok = logits[:, -1].argmax(dim=-1)  # (B,)
            gen[:, 0] = next_tok
            done |= (next_tok == EOS_ID)
            pos = plen
            for t in range(1, max_new_tokens):
                if done.all():
                    break
                if use_aux:
                    logits_t, caches, r_log_t, c_log_t = raw_model.forward_cached(
                        next_tok.unsqueeze(1), kv_caches=caches, start_pos=pos, K=K, grid_size=g, prompt_wall_mask=p_wall, return_aux=True
                    )
                    assert aux_r_gen is not None and aux_c_gen is not None
                    aux_r_gen[:, t] = r_log_t[:, -1].argmax(dim=-1)
                    aux_c_gen[:, t] = c_log_t[:, -1].argmax(dim=-1)
                else:
                    logits_t, caches = raw_model.forward_cached(
                        next_tok.unsqueeze(1), kv_caches=caches, start_pos=pos, K=K, grid_size=g, prompt_wall_mask=p_wall
                    )
                next_tok = logits_t[:, -1].argmax(dim=-1)
                gen[:, t] = torch.where(done, torch.full_like(next_tok, PAD_ID), next_tok)
                done |= (next_tok == EOS_ID)
                pos += 1

        gen_cpu = gen.cpu().numpy()
        aux_r_cpu = aux_r_gen.cpu().numpy() if aux_r_gen is not None else None
        aux_c_cpu = aux_c_gen.cpu().numpy() if aux_c_gen is not None else None
        for j in range(B):
            outcome, c_ok, c_tot = simulate_qa_rollout_detailed(
                grids[st + j],
                g,
                gen_cpu[j].tolist(),
                int(plens[st + j]),
                answer_format=ans_fmt,
                aux_rows=aux_r_cpu[j].tolist() if aux_r_cpu is not None else None,
                aux_cols=aux_c_cpu[j].tolist() if aux_c_cpu is not None else None,
            )
            counts[outcome] += 1
            if ans_fmt == "coord_cot" or use_aux:
                coord_ok_sum += c_ok
                coord_tot_sum += c_tot
                if c_tot > 0 and c_ok == c_tot:
                    coord_exact_mazes += 1

    if was_train:
        raw_model.train()

    res: dict[str, Any] = {"n": N}
    for k, v in counts.items():
        res[k] = round(v / max(1, N) * 100.0, 2)
    res["valid_reach"] = round((counts["exact_shortest"] + counts["valid_suboptimal"]) / max(1, N) * 100.0, 2)
    if ans_fmt == "coord_cot":
        res["rollout_coord_acc"] = round(coord_ok_sum / max(1, coord_tot_sum) * 100.0, 2)
        res["rollout_coord_exact"] = round(coord_exact_mazes / max(1, N) * 100.0, 2)
    elif use_aux:
        res["rollout_aux_coord_acc"] = round(coord_ok_sum / max(1, coord_tot_sum) * 100.0, 2)
        res["rollout_aux_coord_exact"] = round(coord_exact_mazes / max(1, N) * 100.0, 2)
    return res
