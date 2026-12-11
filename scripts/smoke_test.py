#!/usr/bin/env python3
"""Verification & GPU throughput smoke test for ALL Core-4 models (dim=128, h=4, D_eff=16):
  - GPU 0: ouro-2x8  (0.427M)
  - GPU 1: ouro-4x4  (0.854M)
  - GPU 2: basis4-16 (0.858M, iso-param w/ ouro-4x4)
  - GPU 3: deep-16   (3.413M)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze import CORE4_ARCHS, ModelConfig, build_model, count_parameters
from loopinmaze.model import BasisMazeTransformer, LoopedMazeTransformer


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"=== LoopInMaze Core-4 Smoke Test (dim=128, h=4, D_eff=16, device={device}) ===", flush=True)

    for arch in CORE4_ARCHS:
        cfg = ModelConfig(arch=arch, dim=128, n_heads=4, vocab_size=4, num_classes=2)
        m = build_model(cfg).to(device)
        n_p = count_parameters(m)

        # 1. Shapes, zero-init identity start, hooks, and 19x19 zero-shot grid transfer
        x15 = torch.randint(0, 4, (4, 225), device=device)
        x19 = torch.randint(0, 4, (2, 361), device=device)
        with torch.no_grad():
            out15 = m(x15, return_states=True, return_attn=True)
            assert out15["logits"].shape == (4, 225, 2)
            assert len(out15["states"]) == 16
            assert len(out15["attns"]) == 16
            assert out15["attns"][0].shape == (4, 4, 225, 225)
            emb = m.token_embeddings(x15)
            assert torch.allclose(out15["states"][-1], emb, atol=1e-6), f"{arch} zero_init identity failed"
            assert m(x19).shape == (2, 361, 2)
            if isinstance(m, LoopedMazeTransformer):
                assert m(x15, K=m.K_max * 2).shape == (4, 225, 2)
            if isinstance(m, BasisMazeTransformer):
                am = m.alpha_matrices()
                assert am["qkv_proj"].shape == (16, 4)

        # 2. Real bf16 + torch.compile + fused AdamW throughput benchmark (bs=128)
        bs = 128
        mc = torch.compile(build_model(cfg).to(device)) if device.type == "cuda" else m
        opt = torch.optim.AdamW(mc.parameters(), lr=3e-4, weight_decay=0.01, fused=(device.type == "cuda"))
        xb = torch.randint(0, 4, (bs, 225), device=device)
        yb = torch.randint(0, 2, (bs, 225), device=device)
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad():
                loss = F.cross_entropy(mc(xb).reshape(-1, 2), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        n_steps = 100
        t0 = time.perf_counter()
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(mc(xb).reshape(-1, 2), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        sps = n_steps / (time.perf_counter() - t0)
        eta20k = 20000 / sps / 60.0
        print(
            f"  {arch:9s} | params={n_p:>9,d} ({n_p/1e6:.3f}M) | bs={bs} | "
            f"{sps:6.1f} sps ({sps*bs:7.0f} mazes/s) | 20k steps ≈ {eta20k:4.1f} min",
            flush=True,
        )

    print("ALL CORE-4 SMOKE TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
