#!/usr/bin/env python3
"""Self-contained smoke test for LoopInMaze Core-8 2D models, evaluate_split, and 1D AR QAMazeLM.

Requires no dataset files on disk. Pass --bench to run a 100-step GPU throughput benchmark.
"""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.config import ModelConfig
from loopinmaze.data import MazeSplit
from loopinmaze.eval_utils import evaluate_split
from loopinmaze.model import LoopedMazeTransformer, build_model, count_parameters
from loopinmaze.qa_maze_lm import QAMazeLM, QAMazeLMConfig, VOCAB_SIZE_OBS225


class _FixedLogitModel(nn.Module):
    """Dummy model returning fixed (B, S, 2) logits for evaluate_split regression tests."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.logits


def test_2d_models(device: torch.device, bench: bool) -> None:
    print(f"=== [1/3] 2D Core-8 Smoke Tests (device={device}) ===", flush=True)
    specs = [
        ("ouro-1x16", False),
        ("ouro-2x8", False),
        ("hhash2-16", True),
        ("deep-16-shuf", True),
        ("deep-16", False),
    ]
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    for label, shuf in specs:
        arch = "deep-16" if label == "deep-16-shuf" else label
        cfg = ModelConfig(
            arch=arch,
            dim=128,
            n_heads=4,
            vocab_size=4,
            num_classes=2,
            layer_shuffle=shuf,
            layer_shuffle_group=1,
        )
        m = build_model(cfg).to(device)
        m.eval()
        n_p = count_parameters(m)

        x15 = torch.randint(0, 4, (4, 225), device=device)
        x19 = torch.randint(0, 4, (2, 361), device=device)
        with torch.no_grad():
            out15 = m(x15, return_states=True, return_attn=True)
            assert out15["logits"].shape == (4, 225, 2), f"{label} 15x15 logits shape mismatch"
            assert len(out15["states"]) == 16, f"{label} expected 16 states"
            assert len(out15["attns"]) == 16, f"{label} expected 16 attns"
            emb = m.token_embeddings(x15)
            assert torch.allclose(out15["states"][-1], emb, atol=1e-6), f"{label} zero_init identity failed"
            assert m(x19).shape == (2, 361, 2), f"{label} 19x19 zero-shot shape mismatch"
            if isinstance(m, LoopedMazeTransformer):
                assert m(x15, K=m.K_max * 2).shape == (4, 225, 2), f"{label} K-extension failed"

        # 1 backward + optimizer step in train mode (also exercises shuffle fast path)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01, fused=(device.type == "cuda"))
        xb = torch.randint(0, 4, (8, 225), device=device)
        yb = torch.randint(0, 2, (8, 225), device=device)
        opt.zero_grad(set_to_none=True)
        with ctx:
            loss = F.cross_entropy(m(xb).reshape(-1, 2), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        assert torch.isfinite(loss).item(), f"{label} non-finite loss"

        extra = ""
        if bench and device.type == "cuda":
            bs = 128
            mc = torch.compile(build_model(cfg).to(device))
            opt_b = torch.optim.AdamW(mc.parameters(), lr=3e-4, weight_decay=0.01, fused=True)
            xbb = torch.randint(0, 4, (bs, 225), device=device)
            ybb = torch.randint(0, 2, (bs, 225), device=device)
            for _ in range(8):
                opt_b.zero_grad(set_to_none=True)
                with ctx:
                    lb = F.cross_entropy(mc(xbb).reshape(-1, 2), ybb.reshape(-1))
                lb.backward()
                opt_b.step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                opt_b.zero_grad(set_to_none=True)
                with ctx:
                    lb = F.cross_entropy(mc(xbb).reshape(-1, 2), ybb.reshape(-1))
                lb.backward()
                opt_b.step()
            torch.cuda.synchronize()
            sps = 100.0 / (time.perf_counter() - t0)
            extra = f" | bench bs={bs}: {sps:6.1f} sps"

        print(f"  PASS {label:13s} | params={n_p:>9,d} ({n_p/1e6:.3f}M){extra}", flush=True)


def test_evaluate_split(device: torch.device) -> None:
    print("=== [2/3] evaluate_split Regression Tests ===", flush=True)
    # (a) Synthetic 15x15 MazeSplit: wall cells (tok==0) have target -100, open cells have 0/1
    N, g = 4, 15
    S = g * g
    toks = torch.ones((N, S), dtype=torch.long)
    toks[:, 0] = 0  # wall
    toks[:, 1] = 2  # START
    toks[:, 2] = 3  # GOAL
    tgts = torch.zeros((N, S), dtype=torch.long)
    tgts[:, 0] = -100
    tgts[:, 1] = 1
    tgts[:, 2] = 1
    sp15 = MazeSplit(tokens=toks, targets=tgts, path_lengths=torch.full((N,), 1, dtype=torch.long), grid_size=g)

    # Fixed logits: exact GT on open cells, intentional FP (class 1) on wall cell 0
    logits = torch.zeros((N, S, 2), dtype=torch.float32)
    logits[..., 0] = 5.0
    logits[:, 0, 0] = -5.0
    logits[:, 0, 1] = 5.0  # FP on wall!
    logits[:, 1, 0] = -5.0
    logits[:, 1, 1] = 5.0
    logits[:, 2, 0] = -5.0
    logits[:, 2, 1] = 5.0
    dummy = _FixedLogitModel(logits).to(device)

    m_ign = evaluate_split(dummy, sp15, device, use_bf16=False, wall_loss_target=-100)
    assert m_ign["exact"] == 100.0 and m_ign["conn"] is not None, f"wall ignore mismatch: {m_ign}"

    m_wt0 = evaluate_split(dummy, sp15, device, use_bf16=False, wall_loss_target=0)
    assert m_wt0["exact"] == 0.0 and m_wt0["conn"] is not None, f"wall_loss_target=0 FP not caught: {m_wt0}"

    # (b) Synthetic 17x17 Portal-Room split (token values 0..50, targets 0/1)
    gp = 17
    Sp = gp * gp
    pr_toks = torch.randint(0, 51, (N, Sp), dtype=torch.long)
    pr_tgts = torch.randint(0, 2, (N, Sp), dtype=torch.long)
    sp_pr = MazeSplit(tokens=pr_toks, targets=pr_tgts, path_lengths=torch.full((N,), 4, dtype=torch.long), grid_size=gp)
    pr_logits = torch.zeros((N, Sp, 2), dtype=torch.float32)
    pr_logits[..., 0] = 1.0
    dummy_pr = _FixedLogitModel(pr_logits).to(device)

    m_pr = evaluate_split(dummy_pr, sp_pr, device, use_bf16=False, wall_loss_target=0)
    assert m_pr["conn"] is None, f"Expected conn=None on Portal-Room split, got {m_pr}"
    assert 0.0 <= m_pr["exact"] <= 100.0 and 0.0 <= m_pr["f1"] <= 100.0 and m_pr["loss"] >= 0.0

    print(
        f"  PASS evaluate_split | ignore_wall exact={m_ign['exact']:.1f} conn={m_ign['conn']:.1f} "
        f"| wt0 exact={m_wt0['exact']:.1f} conn={m_wt0['conn']:.1f} | portal conn={m_pr['conn']}",
        flush=True,
    )


def test_ar_models(device: torch.device) -> None:
    print(f"=== [3/3] 1D AR QAMazeLM Smoke Tests (device={device}) ===", flush=True)
    specs = [
        ("ouro-2x8", "1d", False),
        ("hhash2-16", "1d", True),
        ("deep-16", "none", False),
    ]
    B, T = 2, 32
    P = 20

    for arch, rope_mode, shuf in specs:
        cfg = QAMazeLMConfig(
            arch=arch,
            dim=128,
            n_heads=4,
            vocab_size=VOCAB_SIZE_OBS225,
            prompt_format="obs225",
            answer_format="action",
            rope_mode=rope_mode,
            layer_shuffle=shuf,
            layer_shuffle_group=1,
            zero_init=True,
        )
        m = QAMazeLM(cfg).to(device)
        m.train()
        x = torch.randint(0, VOCAB_SIZE_OBS225, (B, T), device=device)

        # Forward + backward step (random non-zero init on output heads so cache parity is non-trivial)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, fused=(device.type == "cuda"))
        opt.zero_grad(set_to_none=True)
        lg = m(x[:, :-1])
        assert lg.shape == (B, T - 1, VOCAB_SIZE_OBS225), f"{arch} AR logits shape mismatch"
        loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE_OBS225), x[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        assert torch.isfinite(loss).item(), f"{arch} AR non-finite loss"

        # Verify forward vs forward_cached (prefill + 1-token decode) parity in strict fp32 eval mode (disable TF32 rounding)
        m.eval()
        prev_prec = torch.get_float32_matmul_precision() if device.type == "cuda" else None
        if device.type == "cuda":
            torch.set_float32_matmul_precision("highest")
        try:
            with torch.no_grad():
                full_logits = m(x)
                prefill_logits, caches = m.forward_cached(x[:, :P], kv_caches=None, start_pos=0)
                dec_list = []
                for t in range(P, T):
                    dt, caches = m.forward_cached(x[:, t : t + 1], kv_caches=caches, start_pos=t)
                    dec_list.append(dt)
                cached_logits = torch.cat([prefill_logits] + dec_list, dim=1)
                max_diff = float((full_logits - cached_logits).abs().max().item())
        finally:
            if prev_prec is not None:
                torch.set_float32_matmul_precision(prev_prec)
        assert max_diff < 1e-4, f"{arch} ({rope_mode}) cache parity failed: max_diff={max_diff:.6f}"
        print(
            f"  PASS {arch:10s} rope={rope_mode:4s} shuf={int(shuf)} | "
            f"cache_max_diff={max_diff:.2e}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true", help="Run 100-step GPU bf16+compile throughput benchmark")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    t0 = time.perf_counter()
    test_2d_models(device, bench=args.bench)
    test_evaluate_split(device)
    test_ar_models(device)
    print(f"\nALL SMOKE TESTS PASSED in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
