#!/usr/bin/env python3
"""Mechanistic Verification #1 & #2 on static_wall + R=8 (Core-4, 100k):

  #1. Register Time-Warp Patching (Causal Depth-Clock Test):
      - During forward pass on test_ood_d50[:256] & test_id[:256], transplant the 8 register
        token hidden states from layer L_src into layer L_dst (and continue remaining layers):
          * Fast-forward warp: inject L12 registers at L4  (L4 <- reg@L12)
          * Rewind warp:       inject L4  registers at L12 (L12 <- reg@L4)
          * Freeze registers:  freeze registers at L0 (no clock update) or L4
          * Cross-maze swap:   swap registers from a DIFFERENT maze at L4 / L8 (constant sink vs maze-specific!)
      - Measure both Exact Match% change AND intermediate readout logit-lens progress (F1 at L5..L8 after L4<-L12)!

  #2. ViT-Register Cleanup Analysis (R=0 vs R=8 on static_wall, 3-seed averaged + s42 spatial maps):
      - Corridor L2 norm outlier ratio (max/median, p95/median, std/mean) across L1..L16
      - Corridor attention entropy (bits) and local (d<=2) attention concentration across L1..L16
      - Side-by-side 2D corridor L2 norm maps & summary plots -> outputs/analysis/reg8_mech_viz/fig_reg8_timewarp_and_cleanup.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.config import CORE4_ARCHS, ModelConfig
from loopinmaze.data import MazeSplit, load_maze_dataset
from loopinmaze.model import LoopedMazeTransformer, build_model

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_PATH = ROOT / "data/maze15_master_100k.pt"
R0_ROOT = ROOT / "outputs/maze15_master_100k_static_wall"
R8_ROOT = ROOT / "outputs/maze15_master_100k_static_wall_reg8"
OUT_DIR = ROOT / "outputs/analysis/reg8_mech_viz"
OUT_JSON = OUT_DIR / "reg8_timewarp_and_cleanup_summary.json"
OUT_PNG = OUT_DIR / "fig_reg8_timewarp_and_cleanup.png"

COLORS = {
    "ouro-1x16": "#e63946",
    "ouro-2x8":  "#f4a261",
    "ouro-4x4":  "#2a9d8f",
    "deep-16":   "#264653",
}


def load_ckpt(path: Path) -> torch.nn.Module:
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = build_model(ModelConfig.from_dict(ck["model_config"])).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m


def get_seq(model: torch.nn.Module) -> list[torch.nn.Module]:
    if isinstance(model, LoopedMazeTransformer):
        return [blk for _ in range(model.K_max) for blk in model.layers]
    return list(model.layers)


def batch_f1_exact(logits: torch.Tensor, yb: torch.Tensor) -> tuple[float, float]:
    preds = logits.argmax(dim=-1)
    valid = yb != -100
    ex = float(((preds == yb) | (~valid)).all(dim=-1).float().mean().item() * 100.0)
    p1 = (preds == 1) & valid
    y1 = (yb == 1) & valid
    tp = float((p1 & y1).sum().item())
    fp = float((p1 & (~y1)).sum().item())
    fn = float(((~p1) & y1).sum().item())
    f1 = (2.0 * tp / max(1.0, 2.0 * tp + fp + fn)) * 100.0
    return round(ex, 2), round(f1, 2)


@torch.no_grad()
def run_timewarp_suite(model: torch.nn.Module, split: MazeSplit, n_samples: int = 256) -> dict[str, Any]:
    """Run all causal register time-warp & cross-maze swap interventions."""
    sub = split.slice(n_samples)
    xb = sub.tokens.to(DEVICE, dtype=torch.long)
    yb = sub.targets.to(DEVICE, dtype=torch.long)
    B, S = xb.shape
    R = model.n_registers
    seq = get_seq(model)

    # First collect clean states (L0..L16) for all samples
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        e0 = model._embed_with_registers(xb)
        iw = model._wall_mask_with_registers(xb)
        clean_states = [e0]
        x = e0
        for blk in seq:
            x = blk(x, return_attn=False, attn_mask=None, n_registers=R)
            x = torch.where(iw, e0, x)
            clean_states.append(x)
        clean_ex, clean_f1 = batch_f1_exact(model.readout(clean_states[16][:, :S]), yb)
        # Clean intermediate readout F1 at L4, L6, L8, L12, L16
        clean_lens_f1 = {
            f"L{l}": batch_f1_exact(model.readout(clean_states[l][:, :S]), yb)[1]
            for l in [4, 6, 8, 12, 16]
        }

    def run_intervention(kind: str) -> dict[str, Any]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = e0.clone()
            frozen_reg = None
            lens_f1 = {}
            for l_idx, blk in enumerate(seq, start=1):
                # Pre-layer interventions on register tokens
                if kind == "warp_L4_from_L12" and l_idx == 5:
                    # Right after L4, replace register tokens with L12 register tokens!
                    x = torch.cat([x[:, :S], clean_states[12][:, S:]], dim=1)
                elif kind == "warp_L12_from_L4" and l_idx == 13:
                    # Right after L12, rewind register tokens back to L4!
                    x = torch.cat([x[:, :S], clean_states[4][:, S:]], dim=1)
                elif kind == "warp_L2_from_L14" and l_idx == 3:
                    x = torch.cat([x[:, :S], clean_states[14][:, S:]], dim=1)
                elif kind == "swap_xmaze_L4" and l_idx == 5:
                    # Roll batch by 1 so every maze gets a DIFFERENT maze's L4 registers
                    x = torch.cat([x[:, :S], torch.roll(clean_states[4][:, S:], shifts=1, dims=0)], dim=1)
                elif kind == "swap_xmaze_L8" and l_idx == 9:
                    x = torch.cat([x[:, :S], torch.roll(clean_states[8][:, S:], shifts=1, dims=0)], dim=1)

                x = blk(x, return_attn=False, attn_mask=None, n_registers=R)
                x = torch.where(iw, e0, x)

                if kind == "freeze_reg_L0":
                    x = torch.cat([x[:, :S], e0[:, S:]], dim=1)
                elif kind == "freeze_reg_L4":
                    if l_idx == 4:
                        frozen_reg = x[:, S:].clone()
                    elif l_idx > 4 and frozen_reg is not None:
                        x = torch.cat([x[:, :S], frozen_reg], dim=1)

                if l_idx in (4, 6, 8, 12, 16):
                    lens_f1[f"L{l_idx}"] = batch_f1_exact(model.readout(x[:, :S]), yb)[1]

            ex, f1 = batch_f1_exact(model.readout(x[:, :S]), yb)
            # Also measure how many corridor predictions FLIPPED vs clean at L16
            p_clean = model.readout(clean_states[16][:, :S]).argmax(-1)
            p_new = model.readout(x[:, :S]).argmax(-1)
            valid = yb != -100
            flip_pct = round(float(((p_clean != p_new) & valid).sum().item() / valid.sum().item() * 100.0), 3)
        return {"exact": ex, "f1": f1, "delta_exact": round(ex - clean_ex, 2), "flip_pct": flip_pct, "lens_f1": lens_f1}

    modes = [
        "freeze_reg_L0",
        "freeze_reg_L4",
        "warp_L4_from_L12",
        "warp_L12_from_L4",
        "warp_L2_from_L14",
        "swap_xmaze_L4",
        "swap_xmaze_L8",
    ]
    return {
        "clean_exact": clean_ex,
        "clean_f1": clean_f1,
        "clean_lens_f1": clean_lens_f1,
        "interventions": {m: run_intervention(m) for m in modes},
    }


@torch.no_grad()
def measure_cleanup_metrics(model: torch.nn.Module, split: MazeSplit, n_samples: int = 256) -> dict[str, Any]:
    """Measure corridor L2 norm outliers, attention entropy (bits), and local concentration (d<=2)."""
    sub = split.slice(n_samples)
    g = sub.grid_size
    N, S = sub.tokens.shape
    R = model.n_registers
    coords = torch.tensor([(r, c) for r in range(g) for c in range(g)], device=DEVICE, dtype=torch.long)
    mdist = (coords[:, None, :] - coords[None, :, :]).abs().sum(-1)
    d2_mask = (mdist <= 2)

    norm_max_med = np.zeros(16, dtype=np.float64)
    norm_p95_med = np.zeros(16, dtype=np.float64)
    norm_cv = np.zeros(16, dtype=np.float64)
    attn_ent = np.zeros(16, dtype=np.float64)
    attn_loc_d2 = np.zeros(16, dtype=np.float64)
    onpath_norm_l16 = []
    offpath_norm_l16 = []
    sample_norm_map_l16 = None

    bs = 64
    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sub.targets[st:en].to(DEVICE, dtype=torch.long)
        is_c = xb != 0
        B = xb.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = model(xb, return_states=True, return_attn=True)
        for l_idx in range(16):
            h = res["states"][l_idx][:, :S].float()  # (B, S, D)
            norms = h.norm(dim=-1)  # (B, S)
            aw = res["attns"][l_idx].float()  # (B, H, S+R, S+R)
            # Attention entropy over grid keys (renormalized on grid) AND full keys
            aw_c_full = aw[:, :, :S, :]  # (B, H, S, S+R)
            ent = -(aw_c_full.clamp_min(1e-9) * aw_c_full.clamp_min(1e-9).log2()).sum(dim=-1)  # (B, H, S)
            # Local d<=2 mass among grid keys
            aw_grid = aw[:, :, :S, :S]  # (B, H, S, S)
            loc = (aw_grid * d2_mask[None, None]).sum(dim=-1)  # (B, H, S)

            for bi in range(B):
                cm = is_c[bi]
                cn = norms[bi][cm]
                med = float(cn.median().item()) + 1e-6
                norm_max_med[l_idx] += float(cn.max().item()) / med
                norm_p95_med[l_idx] += float(torch.quantile(cn, 0.95).item()) / med
                norm_cv[l_idx] += float(cn.std().item() / (cn.mean().item() + 1e-6))
                attn_ent[l_idx] += float(ent[bi][:, cm].mean().item())
                attn_loc_d2[l_idx] += float(loc[bi][:, cm].mean().item())
                if l_idx == 15:
                    onp = (yb[bi] == 1) & cm
                    offp = (yb[bi] == 0) & cm
                    onpath_norm_l16.append(float(norms[bi][onp].mean().item()))
                    offpath_norm_l16.append(float(norms[bi][offp].mean().item()))
                    if st == 0 and bi == 14:
                        sample_norm_map_l16 = norms[bi].cpu().numpy().reshape(g, g)

    return {
        "norm_max_over_med": [round(x / N, 3) for x in norm_max_med],
        "norm_p95_over_med": [round(x / N, 3) for x in norm_p95_med],
        "norm_cv": [round(x / N, 3) for x in norm_cv],
        "attn_entropy_bits": [round(x / N, 3) for x in attn_ent],
        "attn_local_d2_pct": [round(x / N * 100.0, 2) for x in attn_loc_d2],
        "l16_off_over_on_norm": round(float(np.mean(offpath_norm_l16) / (np.mean(onpath_norm_l16) + 1e-6)), 3),
        "sample_norm_map_l16": sample_norm_map_l16,
    }


def make_figure(tw_res: dict[str, Any], clean_r0: dict[str, Any], clean_r8: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=160)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.08, wspace=0.22, hspace=0.32)

    # Panel (a): Register Time-Warp & Cross-Maze Swap (ood_d50 ΔExact%)
    ax = axes[0, 0]
    modes = ["freeze_reg_L0", "freeze_reg_L4", "warp_L4_from_L12", "warp_L12_from_L4", "swap_xmaze_L4", "swap_xmaze_L8"]
    mlbls = ["Freeze\n@L0", "Freeze\n@L4", "Fast-Fwd\nL4←L12", "Rewind\nL12←L4", "X-Maze\nSwap L4", "X-Maze\nSwap L8"]
    x = np.arange(len(modes))
    w = 0.19
    for idx, arch in enumerate(CORE4_ARCHS):
        vals = [tw_res[arch]["interventions"][m]["delta_exact"] for m in modes]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=COLORS[arch], label=arch, alpha=0.9)
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=8.5)
    ax.set_ylabel("Δ Exact Match on ood_d50 (%p)", fontsize=9.5)
    ax.set_title("(a) Register Time-Warp vs Cross-Maze Swap (ood_d50)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8.2, loc="lower right", ncol=2)

    # Panel (b): Fast-Forward Time-Warp Effect on L6/L8 Intermediate Readout F1 (ood_d50)
    ax = axes[0, 1]
    x_m = np.arange(len(CORE4_ARCHS))
    w2 = 0.28
    d_l6 = [tw_res[a]["interventions"]["warp_L4_from_L12"]["lens_f1"]["L6"] - tw_res[a]["clean_lens_f1"]["L6"] for a in CORE4_ARCHS]
    d_l8 = [tw_res[a]["interventions"]["warp_L4_from_L12"]["lens_f1"]["L8"] - tw_res[a]["clean_lens_f1"]["L8"] for a in CORE4_ARCHS]
    d_xm = [tw_res[a]["interventions"]["swap_xmaze_L4"]["flip_pct"] for a in CORE4_ARCHS]
    ax.bar(x_m - w2, d_l6, width=w2, color="#2563eb", label="L4←L12 Warp: ΔF1 @ L6")
    ax.bar(x_m,      d_l8, width=w2, color="#7c3aed", label="L4←L12 Warp: ΔF1 @ L8")
    ax.bar(x_m + w2, d_xm, width=w2, color="#f97316", label="X-Maze Swap L4: Cell Flip% @ L16")
    ax.axhline(0, color="#334155", lw=0.9)
    ax.set_xticks(x_m)
    ax.set_xticklabels(CORE4_ARCHS, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Change (%p)", fontsize=9.5)
    ax.set_title("(b) Depth-Clock Shift vs Maze-Specific Flip", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8.0, loc="best")

    # Panel (c): ViT Cleanup — Corridor L2 Norm Outlier Ratio (max / median) across L1..L16 (R=0 dashed vs R=8 solid)
    ax = axes[1, 0]
    ls = np.arange(1, 17)
    for arch in CORE4_ARCHS:
        ax.plot(ls, clean_r0[arch]["norm_max_over_med"], "--", color=COLORS[arch], lw=1.6, alpha=0.65)
        ax.plot(ls, clean_r8[arch]["norm_max_over_med"], "-",  color=COLORS[arch], lw=2.3, label=f"{arch} (R=8)")
    ax.plot([], [], "--", color="#475569", lw=1.6, label="dashed = R=0")
    ax.set_xlabel("Virtual Layer (L1..L16)", fontsize=9.5)
    ax.set_ylabel("Corridor L2 Norm Ratio (Max / Median)", fontsize=9.5)
    ax.set_title("(c) Corridor Norm Outliers: R=0 (dashed) vs R=8 (solid)", fontsize=10.5, fontweight="bold")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.0, loc="upper right", ncol=2)

    # Panel (d): ViT Cleanup — Corridor Attention Entropy (bits) across L1..L16 (R=0 dashed vs R=8 solid)
    ax = axes[1, 1]
    for arch in CORE4_ARCHS:
        ax.plot(ls, clean_r0[arch]["attn_entropy_bits"], "--", color=COLORS[arch], lw=1.6, alpha=0.65)
        ax.plot(ls, clean_r8[arch]["attn_entropy_bits"], "-",  color=COLORS[arch], lw=2.3, label=f"{arch} (R=8)")
    ax.plot([], [], "--", color="#475569", lw=1.6, label="dashed = R=0")
    ax.set_xlabel("Virtual Layer (L1..L16)", fontsize=9.5)
    ax.set_ylabel("Corridor Attention Entropy (bits)", fontsize=9.5)
    ax.set_title("(d) Corridor Attention Entropy: R=0 (dashed) vs R=8 (solid)", fontsize=10.5, fontweight="bold")
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.0, loc="lower left", ncol=2)

    fig.suptitle("Pure Register Tokens (static_wall + R=8): Causal Time-Warp & ViT-Style Cleanup Analysis", fontsize=12.5, fontweight="bold", y=0.965)
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved figure: {OUT_PNG}", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits, _ = load_maze_dataset(DATA_PATH)
    sp_d50 = splits["test_ood_d50"]
    sp_id = splits["test_id"]

    tw_d50: dict[str, Any] = {}
    tw_id: dict[str, Any] = {}
    clean_r0: dict[str, Any] = {}
    clean_r8: dict[str, Any] = {}

    print("=== #1. Register Time-Warp & Cross-Maze Swap (ood_d50[:256], s42) ===", flush=True)
    for arch in CORE4_ARCHS:
        m_r8 = load_ckpt(R8_ROOT / f"{arch}_d128_h4_s42/checkpoint_best_val.pt")
        m_r0 = load_ckpt(R0_ROOT / f"{arch}_d128_h4_s42/checkpoint_best_val.pt")

        tw_d50[arch] = run_timewarp_suite(m_r8, sp_d50, n_samples=256)
        tw_id[arch]  = run_timewarp_suite(m_r8, sp_id,  n_samples=256)
        clean_r0[arch] = measure_cleanup_metrics(m_r0, sp_id, n_samples=256)
        clean_r8[arch] = measure_cleanup_metrics(m_r8, sp_id, n_samples=256)

        iv = tw_d50[arch]["interventions"]
        print(
            f"  {arch:9s} (clean d50={tw_d50[arch]['clean_exact']:5.1f}%): "
            f"frzL0={iv['freeze_reg_L0']['delta_exact']:+5.1f} | frzL4={iv['freeze_reg_L4']['delta_exact']:+5.1f} | "
            f"L4<-L12={iv['warp_L4_from_L12']['delta_exact']:+5.1f} | L12<-L4={iv['warp_L12_from_L4']['delta_exact']:+5.1f} | "
            f"L2<-L14={iv['warp_L2_from_L14']['delta_exact']:+5.1f} | "
            f"XSwapL4={iv['swap_xmaze_L4']['delta_exact']:+5.1f} (flip={iv['swap_xmaze_L4']['flip_pct']:.2f}%) | "
            f"XSwapL8={iv['swap_xmaze_L8']['delta_exact']:+5.1f} (flip={iv['swap_xmaze_L8']['flip_pct']:.2f}%)",
            flush=True,
        )
        r0_m, r8_m = clean_r0[arch], clean_r8[arch]
        print(
            f"            Cleanup (id): NormMax/Med avg {np.mean(r0_m['norm_max_over_med']):.2f}->{np.mean(r8_m['norm_max_over_med']):.2f} "
            f"(L16: {r0_m['norm_max_over_med'][-1]:.2f}->{r8_m['norm_max_over_med'][-1]:.2f}) | "
            f"AttnEnt avg {np.mean(r0_m['attn_entropy_bits']):.2f}->{np.mean(r8_m['attn_entropy_bits']):.2f} bits | "
            f"Local(d<=2) avg {np.mean(r0_m['attn_local_d2_pct']):.1f}%->{np.mean(r8_m['attn_local_d2_pct']):.1f}%",
            flush=True,
        )
        del m_r8, m_r0
        torch.cuda.empty_cache()

    make_figure(tw_d50, clean_r0, clean_r8)

    # Strip numpy maps before JSON dump
    def strip_maps(d):
        return {a: {k: v for k, v in vals.items() if k != "sample_norm_map_l16"} for a, vals in d.items()}

    payload = {
        "timewarp_ood_d50": tw_d50,
        "timewarp_test_id": tw_id,
        "cleanup_r0_test_id": strip_maps(clean_r0),
        "cleanup_r8_test_id": strip_maps(clean_r8),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
