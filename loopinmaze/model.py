"""Clean, high-throughput 2D-RoPE Pre-RMSNorm SwiGLU Transformers for LoopInMaze Core-4.

Supports all Core-4 architectures cleanly under one unified design:
  - ouro-2x8  : LoopedMazeTransformer (2 physical layers x 8 loops,  0.427M)
  - ouro-4x4  : LoopedMazeTransformer (4 physical layers x 4 loops,  0.854M)
  - basis4-16 : BasisMazeTransformer  (16 layers mixing 4 bases,     0.858M, iso-param w/ ouro-4x4)
  - deep-16   : DeepMazeTransformer   (16 independent untied layers, 3.413M)

Key performance & research design choices:
  1. Pre-cached 2D RoPE (cos_r, sin_r, cos_c, sin_c) per grid size G -> zero per-layer allocations
     and automatic zero-shot transfer to larger grids (e.g. 15x15 -> 19x19, 21x21).
  2. Non-causal full-grid SDPA called with attn_mask=None, is_causal=False -> always hits fused
     FlashAttention / cuDNN SDPA fast path.
  3. Zero-initialized residual output projections (o_proj, w3) for clean identity-start dynamics.
  4. Built-in hooks (K override, return_states, return_attn, skip_layers) for probing & intervention.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class Rotary2DPositionEmbedding(nn.Module):
    """2D Axial RoPE with per-grid-size precomputed (cos, sin) cache."""

    def __init__(self, head_dim: int, max_grid_size: int = 64, theta: float = 10000.0, register_pos_mode: str = "none"):
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"2D RoPE head_dim must be divisible by 4, got {head_dim}")
        self.head_dim = head_dim
        self.half_dim = head_dim // 2
        self.theta = theta
        self.register_pos_mode = register_pos_mode
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.half_dim, 2).float() / self.half_dim))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)
        self._grid_cache: dict[
            tuple[int, torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self._reg_cache: dict[
            tuple[int, int, torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def _get_2d_freqs(
        self, g: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (g, device, dtype)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        t = torch.arange(g, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self._inv_freq.to(device=device))  # (G, half_dim//2)
        cos_1d = torch.cos(freqs).to(dtype=dtype)
        sin_1d = torch.sin(freqs).to(dtype=dtype)
        cos_r = cos_1d.repeat_interleave(g, dim=0)  # (G*G, half_dim//2)
        sin_r = sin_1d.repeat_interleave(g, dim=0)
        cos_c = cos_1d.repeat(g, 1)
        sin_c = sin_1d.repeat(g, 1)
        out = (cos_r, sin_r, cos_c, sin_c)
        self._grid_cache[key] = out
        return out

    def _get_reg_grid_freqs(
        self, g: int, n_registers: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (g, n_registers, device, dtype)
        cached = self._reg_cache.get(key)
        if cached is not None:
            return cached
        m = math.isqrt(n_registers)
        if m * m != n_registers:
            raise ValueError(f"register_pos_mode='grid' requires square n_registers (e.g. 9=3x3), got {n_registers}")
        # Evenly spaced block centers spanning [0, g-1] (e.g. g=15, m=3 -> [2.0, 7.0, 12.0])
        t = (torch.arange(m, device=device, dtype=torch.float32) + 0.5) * (float(g) / float(m)) - 0.5
        freqs = torch.outer(t, self._inv_freq.to(device=device))  # (m, half_dim//2)
        cos_1d = torch.cos(freqs).to(dtype=dtype)
        sin_1d = torch.sin(freqs).to(dtype=dtype)
        cos_r = cos_1d.repeat_interleave(m, dim=0)  # (m*m, half_dim//2)
        sin_r = sin_1d.repeat_interleave(m, dim=0)
        cos_c = cos_1d.repeat(m, 1)
        sin_c = sin_1d.repeat(m, 1)
        out = (cos_r, sin_r, cos_c, sin_c)
        self._reg_cache[key] = out
        return out

    def _apply_2d_rope(
        self,
        x_part: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
        cos_c: torch.Tensor,
        sin_c: torch.Tensor,
    ) -> torch.Tensor:
        xr = x_part[..., : self.half_dim]
        xc = x_part[..., self.half_dim :]
        xr0, xr1 = xr[..., 0::2], xr[..., 1::2]
        xc0, xc1 = xc[..., 0::2], xc[..., 1::2]
        xr_out = torch.stack([xr0 * cos_r - xr1 * sin_r, xr0 * sin_r + xr1 * cos_r], dim=-1).flatten(-2)
        xc_out = torch.stack([xc0 * cos_c - xc1 * sin_c, xc0 * sin_c + xc1 * cos_c], dim=-1).flatten(-2)
        return torch.cat([xr_out, xc_out], dim=-1)

    def forward(self, x: torch.Tensor, n_registers: int = 0) -> torch.Tensor:
        """Apply 2D rotary embeddings to grid tokens, and optionally to m*m spatial anchor registers."""
        if n_registers > 0:
            x_grid = x[..., :-n_registers, :]
            x_reg = x[..., -n_registers:, :]
        else:
            x_grid = x
            x_reg = None
        seq_len = x_grid.shape[-2]
        g = math.isqrt(seq_len)
        if g * g != seq_len:
            raise ValueError(f"Rotary2DPositionEmbedding expects square G*G seq_len, got {seq_len}")
        cos_r, sin_r, cos_c, sin_c = self._get_2d_freqs(g, x.device, x.dtype)
        out = self._apply_2d_rope(x_grid, cos_r, sin_r, cos_c, sin_c)
        if x_reg is not None:
            if self.register_pos_mode == "grid":
                rcos_r, rsin_r, rcos_c, rsin_c = self._get_reg_grid_freqs(g, n_registers, x.device, x.dtype)
                x_reg = self._apply_2d_rope(x_reg, rcos_r, rsin_r, rcos_c, rsin_c)
            return torch.cat([out, x_reg], dim=-2)
        return out


class BasisMixingLinear(nn.Module):
    """Depth-axis shared basis linear layer: W_l = sum_{m=1..M} alpha_{l,m} * B_m.

    Owns only M scalar mixing weights `alpha` (initialized as a random unit vector -> zero
    periodic loop bias at step 0), while sharing the M full-rank basis matrices `B_m` stored
    in `BasisMazeTransformer.basis_pools`.
    """

    def __init__(self, basis_pools: nn.ParameterDict, role_name: str, basis_rank: int):
        super().__init__()
        self.role_name = role_name
        self.basis_rank = basis_rank
        # Store inside a 1-tuple so PyTorch doesn't re-register shared pool as child params per layer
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
    but each layer draws a fixed deterministic pseudo-independent weight matrix via a layer-specific
    without-replacement index permutation and Rademacher +/-1 sign mask:
        W_l[i, j] = sign_l[i, j] * pool_flat[perm_l[i, j]]
    Exact matrix parameter parity with ouro-Mx(N/M) and basisM-N while removing both periodic
    operator tying and smooth shared-subspace mixing.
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


def _swiglu_hidden_dim(dim: int, multiple_of: int) -> int:
    h = int(2 * (4 * dim) / 3)
    return multiple_of * ((h + multiple_of - 1) // multiple_of)


class FeedForwardSwiGLU(nn.Module):
    """Fused SwiGLU FFN supporting standard dense, shared basis mixing, or depth-hashed weights."""

    def __init__(
        self,
        dim: int,
        multiple_of: int = 64,
        basis_pools: nn.ParameterDict | None = None,
        basis_rank: int = 0,
        hash_pools: nn.ParameterDict | None = None,
        hash_mult: int = 0,
        layer_idx: int = 0,
        hash_seed: int = 1337,
    ):
        super().__init__()
        hidden_dim = _swiglu_hidden_dim(dim, multiple_of)
        self.hidden_dim = hidden_dim
        if basis_pools is not None and basis_rank > 0:
            self.w1_w2: nn.Module = BasisMixingLinear(basis_pools, "w1_w2", basis_rank)
            self.w3: nn.Module = BasisMixingLinear(basis_pools, "w3", basis_rank)
        elif hash_pools is not None and hash_mult > 0:
            self.w1_w2 = HashedDepthLinear(hash_pools, "w1_w2", 2 * hidden_dim, dim, hash_mult, layer_idx, 2, hash_seed)
            self.w3 = HashedDepthLinear(hash_pools, "w3", dim, hidden_dim, hash_mult, layer_idx, 3, hash_seed)
        else:
            self.w1_w2 = nn.Linear(dim, 2 * hidden_dim, bias=False)
            self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w1, w2 = self.w1_w2(x).chunk(2, dim=-1)
        return self.w3(F.silu(w1) * w2)


class MultiHeadAttention(nn.Module):
    """Non-causal full-grid MHA with Flash/cuDNN SDPA fast path."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        rope: Rotary2DPositionEmbedding | None,
        basis_pools: nn.ParameterDict | None = None,
        basis_rank: int = 0,
        hash_pools: nn.ParameterDict | None = None,
        hash_mult: int = 0,
        layer_idx: int = 0,
        hash_seed: int = 1337,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.rope = rope
        if basis_pools is not None and basis_rank > 0:
            self.qkv_proj: nn.Module = BasisMixingLinear(basis_pools, "qkv_proj", basis_rank)
            self.o_proj: nn.Module = BasisMixingLinear(basis_pools, "o_proj", basis_rank)
        elif hash_pools is not None and hash_mult > 0:
            self.qkv_proj = HashedDepthLinear(hash_pools, "qkv_proj", 3 * dim, dim, hash_mult, layer_idx, 0, hash_seed)
            self.o_proj = HashedDepthLinear(hash_pools, "o_proj", dim, dim, hash_mult, layer_idx, 1, hash_seed)
        else:
            self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
        attn_mask: torch.Tensor | None = None,
        n_registers: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, S, D = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q, n_registers=n_registers)
            k = self.rope(k, n_registers=n_registers)

        if return_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, -1e9)
            attn_weights = F.softmax(scores, dim=-1)
            out = torch.matmul(attn_weights.to(v.dtype), v)
            out = out.transpose(1, 2).contiguous().view(B, S, D)
            return self.o_proj(out), attn_weights

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.o_proj(out)


def _drop_path(delta: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return delta
    keep_prob = 1.0 - drop_prob
    shape = (delta.shape[0],) + (1,) * (delta.ndim - 1)
    mask = delta.new_empty(shape).bernoulli_(keep_prob)
    return delta * (mask / keep_prob)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Attention + SwiGLU block with optional per-sample Stochastic Depth."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        ffn_multiple_of: int,
        rope: Rotary2DPositionEmbedding | None,
        norm_eps: float = 1e-5,
        drop_path: float = 0.0,
        basis_pools: nn.ParameterDict | None = None,
        basis_rank: int = 0,
        hash_pools: nn.ParameterDict | None = None,
        hash_mult: int = 0,
        layer_idx: int = 0,
        hash_seed: int = 1337,
    ):
        super().__init__()
        self.drop_path = float(drop_path)
        self.attn_norm = nn.RMSNorm(dim, eps=norm_eps)
        self.attn = MultiHeadAttention(
            dim, n_heads, rope,
            basis_pools=basis_pools, basis_rank=basis_rank,
            hash_pools=hash_pools, hash_mult=hash_mult, layer_idx=layer_idx, hash_seed=hash_seed,
        )
        self.ffn_norm = nn.RMSNorm(dim, eps=norm_eps)
        self.ffn = FeedForwardSwiGLU(
            dim, multiple_of=ffn_multiple_of,
            basis_pools=basis_pools, basis_rank=basis_rank,
            hash_pools=hash_pools, hash_mult=hash_mult, layer_idx=layer_idx, hash_seed=hash_seed,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
        attn_mask: torch.Tensor | None = None,
        n_registers: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        use_dp = self.training and self.drop_path > 0.0
        x_in = x if use_dp else None
        if return_attn:
            attn_out, attn_w = self.attn(
                self.attn_norm(x), return_attn=True, attn_mask=attn_mask, n_registers=n_registers
            )
            x = x + attn_out
            x = x + self.ffn(self.ffn_norm(x))
            if use_dp and x_in is not None:
                x = x_in + _drop_path(x - x_in, self.drop_path, True)
            return x, attn_w

        x = x + self.attn(self.attn_norm(x), return_attn=False, attn_mask=attn_mask, n_registers=n_registers)
        x = x + self.ffn(self.ffn_norm(x))
        if use_dp and x_in is not None:
            x = x_in + _drop_path(x - x_in, self.drop_path, True)
        return x


class _BaseMazeTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg.dim
        self.num_classes = cfg.num_classes
        self.attn_mask_mode = getattr(cfg, "attn_mask_mode", "global")
        self.n_registers = int(getattr(cfg, "n_registers", 0))
        self._spatial_mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self.token_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        if getattr(cfg, "emb_init_mode", "default") == "ortho_unit":
            nn.init.orthogonal_(self.token_embeddings.weight)
            with torch.no_grad():
                self.token_embeddings.weight.copy_(F.normalize(self.token_embeddings.weight, dim=-1))
        if self.n_registers > 0:
            # Match N(0, 1) initial norm scale of nn.Embedding so registers & grid tokens share identical RMS scale
            self.register_tokens = nn.Parameter(torch.randn(1, self.n_registers, cfg.dim))
        else:
            self.register_tokens = None
        self.rope = (
            Rotary2DPositionEmbedding(
                cfg.head_dim,
                max_grid_size=cfg.max_grid_size,
                register_pos_mode=getattr(cfg, "register_pos_mode", "none"),
            )
            if cfg.use_2d_rope
            else None
        )
        self.norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(cfg.dim, cfg.num_classes, bias=False)

    def _get_spatial_mask(
        self, seq_len: int, device: torch.device, tokens: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        if self.attn_mask_mode in ("global", "static_wall"):
            return None
        if self.attn_mask_mode == "no_wall":
            if tokens is None:
                raise ValueError("attn_mask_mode='no_wall' requires tokens tensor")
            is_corr = tokens != 0  # (B, S), True for FREE/START/GOAL, False for WALL
            eye_key = (-1, seq_len, device)
            eye = self._spatial_mask_cache.get(eye_key)
            if eye is None:
                eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
                self._spatial_mask_cache[eye_key] = eye
            # Corridor queries attend ONLY to corridor keys; wall queries attend ONLY to self (NaN-free, 100% isolated)
            mask = (is_corr.unsqueeze(2) & is_corr.unsqueeze(1)) | ((~is_corr).unsqueeze(2) & eye)
            return mask.unsqueeze(1)  # (B, 1, S, S) bool, True = attend
        g = math.isqrt(seq_len)
        if g * g != seq_len:
            raise ValueError(f"Spatial mask expects square G*G seq_len, got {seq_len}")
        key = (g, device)
        cached = self._spatial_mask_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(seq_len, device=device)
        r, c = idx // g, idx % g
        dr = (r.unsqueeze(1) - r.unsqueeze(0)).abs()
        dc = (c.unsqueeze(1) - c.unsqueeze(0)).abs()
        if self.attn_mask_mode == "nb4":
            mask = (dr + dc) <= 1
        elif self.attn_mask_mode == "win3":
            mask = (dr <= 1) & (dc <= 1)
        elif self.attn_mask_mode == "win5":
            mask = (dr <= 2) & (dc <= 2)
        elif self.attn_mask_mode == "win7":
            mask = (dr <= 3) & (dc <= 3)
        else:
            raise ValueError(f"Unknown attn_mask_mode: {self.attn_mask_mode!r}")
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, S, S) bool, True = attend
        self._spatial_mask_cache[key] = mask
        return mask

    def _embed_with_registers(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(tokens)
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(tokens.shape[0], -1, -1).to(dtype=x.dtype)
            x = torch.cat([x, regs], dim=1)
        return x

    def _wall_mask_with_registers(self, tokens: torch.Tensor) -> torch.Tensor:
        is_wall = tokens == 0  # (B, S)
        if self.n_registers > 0:
            reg_false = torch.zeros((tokens.shape[0], self.n_registers), dtype=torch.bool, device=tokens.device)
            is_wall = torch.cat([is_wall, reg_false], dim=1)
        return is_wall.unsqueeze(-1)

    def readout(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.norm(x))


class LoopedMazeTransformer(_BaseMazeTransformer):
    """Weight-tied Looped Transformer (ouro-LxK, e.g. ouro-2x8, ouro-4x4)."""

    def __init__(self, cfg: ModelConfig, n_recurrent_layers: int, K_max: int):
        super().__init__(cfg)
        self.n_recurrent_layers = n_recurrent_layers
        self.K_max = K_max
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.dim,
                    n_heads=cfg.n_heads,
                    ffn_multiple_of=cfg.ffn_multiple_of,
                    rope=self.rope,
                    norm_eps=cfg.norm_eps,
                    drop_path=0.0,
                )
                for _ in range(n_recurrent_layers)
            ]
        )
        if cfg.zero_init:
            for blk in self.layers:
                nn.init.zeros_(blk.attn.o_proj.weight)
                nn.init.zeros_(blk.ffn.w3.weight)

    def forward(
        self,
        tokens: torch.Tensor,
        K: int | None = None,
        return_all_iterations: bool = False,
        return_states: bool = False,
        return_attn: bool = False,
        skip_layers: set[int] | None = None,
    ) -> Any:
        k_use = self.K_max if K is None else K
        S_grid = tokens.shape[1]
        x = self._embed_with_registers(tokens)
        static_wall = self.attn_mask_mode == "static_wall"
        if static_wall:
            e0 = x
            is_wall = self._wall_mask_with_registers(tokens)
        attn_mask = self._get_spatial_mask(S_grid, tokens.device, tokens=tokens)
        states: list[torch.Tensor] = []
        attns: list[torch.Tensor] = []
        all_logits: list[torch.Tensor] = []
        v_layer = 0

        for _ in range(k_use):
            for layer in self.layers:
                v_layer += 1
                if skip_layers and v_layer in skip_layers:
                    if return_states:
                        states.append(x)
                    continue
                if return_attn:
                    x, aw = layer(x, return_attn=True, attn_mask=attn_mask, n_registers=self.n_registers)
                    attns.append(aw)
                else:
                    x = layer(x, return_attn=False, attn_mask=attn_mask, n_registers=self.n_registers)
                if static_wall:
                    x = torch.where(is_wall, e0, x)
                if return_states:
                    states.append(x)
            if return_all_iterations:
                all_logits.append(self.readout(x[:, :S_grid]))

        logits = all_logits[-1] if return_all_iterations else self.readout(x[:, :S_grid])
        if return_states or return_attn:
            return {"logits": logits, "states": states, "attns": attns}
        if return_all_iterations:
            return logits, all_logits
        return logits


class BasisMazeTransformer(_BaseMazeTransformer):
    """Depth-axis Basis-Mixing Transformer (basisM-N, e.g. basis4-16).

    All N layers share M full-rank basis blocks in `self.basis_pools`, mixed per layer via
    learned scalar coefficients `alpha` (iso-param with ouro-Mx(N/M) without periodic tying).
    """

    def __init__(self, cfg: ModelConfig, basis_rank: int, n_layers: int):
        super().__init__(cfg)
        self.basis_rank = basis_rank
        self.n_layers = n_layers
        hidden_dim = _swiglu_hidden_dim(cfg.dim, cfg.ffn_multiple_of)
        role_shapes = (
            ("qkv_proj", cfg.dim, 3 * cfg.dim),
            ("o_proj", cfg.dim, cfg.dim),
            ("w1_w2", cfg.dim, 2 * hidden_dim),
            ("w3", hidden_dim, cfg.dim),
        )
        self.basis_pools = nn.ParameterDict()
        for role_name, inf, outf in role_shapes:
            basis = nn.Parameter(torch.empty(basis_rank, outf, inf))
            bound = 1.0 / math.sqrt(inf)
            nn.init.uniform_(basis, -bound, bound)
            self.basis_pools[role_name] = basis

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.dim,
                    n_heads=cfg.n_heads,
                    ffn_multiple_of=cfg.ffn_multiple_of,
                    rope=self.rope,
                    norm_eps=cfg.norm_eps,
                    drop_path=cfg.drop_path_rate,
                    basis_pools=self.basis_pools,
                    basis_rank=basis_rank,
                )
                for _ in range(n_layers)
            ]
        )
        if cfg.zero_init:
            nn.init.zeros_(self.basis_pools["o_proj"])
            nn.init.zeros_(self.basis_pools["w3"])

    def alpha_matrices(self) -> dict[str, torch.Tensor]:
        """Return (n_layers, basis_rank) mixing coefficient matrices per role for analysis."""
        return {
            "qkv_proj": torch.stack([blk.attn.qkv_proj.alpha.detach() for blk in self.layers]),
            "o_proj":   torch.stack([blk.attn.o_proj.alpha.detach() for blk in self.layers]),
            "w1_w2":    torch.stack([blk.ffn.w1_w2.alpha.detach() for blk in self.layers]),
            "w3":       torch.stack([blk.ffn.w3.alpha.detach() for blk in self.layers]),
        }

    def forward(
        self,
        tokens: torch.Tensor,
        return_states: bool = False,
        return_attn: bool = False,
        skip_layers: set[int] | None = None,
    ) -> Any:
        S_grid = tokens.shape[1]
        x = self._embed_with_registers(tokens)
        static_wall = self.attn_mask_mode == "static_wall"
        if static_wall:
            e0 = x
            is_wall = self._wall_mask_with_registers(tokens)
        attn_mask = self._get_spatial_mask(S_grid, tokens.device, tokens=tokens)
        states: list[torch.Tensor] = []
        attns: list[torch.Tensor] = []
        for l_idx, layer in enumerate(self.layers, start=1):
            if skip_layers and l_idx in skip_layers:
                if return_states:
                    states.append(x)
                continue
            if return_attn:
                x, aw = layer(x, return_attn=True, attn_mask=attn_mask, n_registers=self.n_registers)
                attns.append(aw)
            else:
                x = layer(x, return_attn=False, attn_mask=attn_mask, n_registers=self.n_registers)
            if static_wall:
                x = torch.where(is_wall, e0, x)
            if return_states:
                states.append(x)
        logits = self.readout(x[:, :S_grid])
        if return_states or return_attn:
            return {"logits": logits, "states": states, "attns": attns}
        return logits


class DeepMazeTransformer(_BaseMazeTransformer):
    """Untied Deep Transformer baseline (deep-N, e.g. deep-16)."""

    def __init__(self, cfg: ModelConfig, n_layers: int):
        super().__init__(cfg)
        self.n_layers = n_layers
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.dim,
                    n_heads=cfg.n_heads,
                    ffn_multiple_of=cfg.ffn_multiple_of,
                    rope=self.rope,
                    norm_eps=cfg.norm_eps,
                    drop_path=cfg.drop_path_rate,
                )
                for _ in range(n_layers)
            ]
        )
        if cfg.zero_init:
            for blk in self.layers:
                nn.init.zeros_(blk.attn.o_proj.weight)
                nn.init.zeros_(blk.ffn.w3.weight)

    def forward(
        self,
        tokens: torch.Tensor,
        return_states: bool = False,
        return_attn: bool = False,
        skip_layers: set[int] | None = None,
    ) -> Any:
        S_grid = tokens.shape[1]
        x = self._embed_with_registers(tokens)
        static_wall = self.attn_mask_mode == "static_wall"
        if static_wall:
            e0 = x
            is_wall = self._wall_mask_with_registers(tokens)
        attn_mask = self._get_spatial_mask(S_grid, tokens.device, tokens=tokens)
        states: list[torch.Tensor] = []
        attns: list[torch.Tensor] = []
        for l_idx, layer in enumerate(self.layers, start=1):
            if skip_layers and l_idx in skip_layers:
                if return_states:
                    states.append(x)
                continue
            if return_attn:
                x, aw = layer(x, return_attn=True, attn_mask=attn_mask, n_registers=self.n_registers)
                attns.append(aw)
            else:
                x = layer(x, return_attn=False, attn_mask=attn_mask, n_registers=self.n_registers)
            if static_wall:
                x = torch.where(is_wall, e0, x)
            if return_states:
                states.append(x)
        logits = self.readout(x[:, :S_grid])
        if return_states or return_attn:
            return {"logits": logits, "states": states, "attns": attns}
        return logits


class HashMazeTransformer(_BaseMazeTransformer):
    """Depth-axis Weight-Hashed Transformer (hashM-N, e.g. hash2-16).

    All N layers share an M-block parameter pool in `self.hash_pools`, mapped per layer via
    fixed deterministic bijective permutations & Rademacher +/-1 signs (iso-param with ouro-Mx(N/M)
    and basisM-N while removing both periodic operator tying and low-rank shared-subspace mixing).
    """

    def __init__(self, cfg: ModelConfig, hash_mult: int, n_layers: int):
        super().__init__(cfg)
        self.hash_mult = hash_mult
        self.n_layers = n_layers
        hidden_dim = _swiglu_hidden_dim(cfg.dim, cfg.ffn_multiple_of)
        role_shapes = (
            ("qkv_proj", cfg.dim, 3 * cfg.dim),
            ("o_proj", cfg.dim, cfg.dim),
            ("w1_w2", cfg.dim, 2 * hidden_dim),
            ("w3", hidden_dim, cfg.dim),
        )
        self.hash_pools = nn.ParameterDict()
        for role_name, inf, outf in role_shapes:
            pool = nn.Parameter(torch.empty(hash_mult, outf, inf))
            bound = 1.0 / math.sqrt(inf)
            nn.init.uniform_(pool, -bound, bound)
            self.hash_pools[role_name] = pool

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.dim,
                    n_heads=cfg.n_heads,
                    ffn_multiple_of=cfg.ffn_multiple_of,
                    rope=self.rope,
                    norm_eps=cfg.norm_eps,
                    drop_path=cfg.drop_path_rate,
                    hash_pools=self.hash_pools,
                    hash_mult=hash_mult,
                    layer_idx=li,
                    hash_seed=cfg.hash_seed,
                )
                for li in range(n_layers)
            ]
        )
        if cfg.zero_init:
            nn.init.zeros_(self.hash_pools["o_proj"])
            nn.init.zeros_(self.hash_pools["w3"])

    def forward(
        self,
        tokens: torch.Tensor,
        return_states: bool = False,
        return_attn: bool = False,
        skip_layers: set[int] | None = None,
    ) -> Any:
        S_grid = tokens.shape[1]
        x = self._embed_with_registers(tokens)
        static_wall = self.attn_mask_mode == "static_wall"
        if static_wall:
            e0 = x
            is_wall = self._wall_mask_with_registers(tokens)
        attn_mask = self._get_spatial_mask(S_grid, tokens.device, tokens=tokens)
        states: list[torch.Tensor] = []
        attns: list[torch.Tensor] = []
        for l_idx, layer in enumerate(self.layers, start=1):
            if skip_layers and l_idx in skip_layers:
                if return_states:
                    states.append(x)
                continue
            if return_attn:
                x, aw = layer(x, return_attn=True, attn_mask=attn_mask, n_registers=self.n_registers)
                attns.append(aw)
            else:
                x = layer(x, return_attn=False, attn_mask=attn_mask, n_registers=self.n_registers)
            if static_wall:
                x = torch.where(is_wall, e0, x)
            if return_states:
                states.append(x)
        logits = self.readout(x[:, :S_grid])
        if return_states or return_attn:
            return {"logits": logits, "states": states, "attns": attns}
        return logits


def build_model(cfg: ModelConfig) -> LoopedMazeTransformer | BasisMazeTransformer | HashMazeTransformer | DeepMazeTransformer:
    mtype, a, b = cfg.parse_arch()
    if mtype == "looped":
        if cfg.drop_path_rate > 0.0:
            raise ValueError("drop_path_rate is only supported for untied deep-N / basisM-N / hashM-N models")
        return LoopedMazeTransformer(cfg, n_recurrent_layers=a, K_max=b)
    if mtype == "basis":
        return BasisMazeTransformer(cfg, basis_rank=a, n_layers=b)
    if mtype == "hash":
        return HashMazeTransformer(cfg, hash_mult=a, n_layers=b)
    return DeepMazeTransformer(cfg, n_layers=a)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
