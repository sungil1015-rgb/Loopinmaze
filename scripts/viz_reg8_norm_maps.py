#!/usr/bin/env python3
"""Visualize actual 2D Corridor L2 Norm Maps: static_wall (R=0) vs static_wall + R=8 (Core-4).

Finds an All-8-PASS ood_d50 maze and renders normalized corridor L2 norms (norm / corridor_median)
at L8 and L16 side by side on a shared color scale so norm-outlier cleanup is visually unmistakable.

Output:
  - outputs/analysis/reg8_mech_viz/fig2_reg8_corridor_norm_maps.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.config import CORE4_ARCHS, ModelConfig
from loopinmaze.data import load_maze_dataset
from loopinmaze.model import build_model

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_PATH = ROOT / "data/maze15_master_100k.pt"
R0_ROOT = ROOT / "outputs/maze15_master_100k_static_wall"
R8_ROOT = ROOT / "outputs/maze15_master_100k_static_wall_reg8"
OUT_PNG = ROOT / "outputs/analysis/reg8_mech_viz/fig2_reg8_corridor_norm_maps.png"


def load_ckpt(path: Path) -> torch.nn.Module:
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = build_model(ModelConfig.from_dict(ck["model_config"])).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m


def draw_gt(ax: plt.Axes, g2: np.ndarray, y2: np.ndarray, title: str) -> None:
    g = g2.shape[0]
    rgb = np.ones((g, g, 3), dtype=np.float32)
    rgb[g2 == 0] = [0.15, 0.18, 0.23]
    rgb[g2 == 1] = [0.95, 0.96, 0.98]
    rgb[(y2 == 1) & (g2 == 1)] = [0.22, 0.74, 0.97]
    rgb[g2 == 2] = [0.13, 0.77, 0.37]
    rgb[g2 == 3] = [0.94, 0.27, 0.27]
    ax.imshow(rgb, interpolation="nearest")
    sr, sc = np.argwhere(g2 == 2)[0]
    gr, gc = np.argwhere(g2 == 3)[0]
    ax.text(sc, sr, "S", color="white", ha="center", va="center", fontsize=6.8, fontweight="bold")
    ax.text(gc, gr, "G", color="white", ha="center", va="center", fontsize=6.8, fontweight="bold")
    ax.set_title(title, fontsize=8.8, fontweight="bold", pad=4)
    ax.set_xticks([]); ax.set_yticks([])


def draw_norm_map(ax: plt.Axes, g2: np.ndarray, y2: np.ndarray, norm_2d: np.ndarray, title: str, vmax: float = 4.5) -> plt.cm.ScalarMappable:
    is_c = g2 != 0
    med = float(np.median(norm_2d[is_c])) + 1e-6
    rel = norm_2d / med
    max_med = float(rel[is_c].max())

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color="#1e2430")
    masked = np.ma.masked_where(~is_c, rel)
    im = ax.imshow(masked, cmap=cmap, vmin=0.35, vmax=vmax, interpolation="nearest")

    # Subtle cyan outline dots on GT shortest path so reader can see OnPath valley vs OffPath peaks
    pr, pc = np.where((y2 == 1) & (g2 == 1))
    ax.scatter(pc, pr, s=6.5, color="#38bdf8", alpha=0.80, linewidths=0, zorder=4)
    sr, sc = np.argwhere(g2 == 2)[0]
    gr, gc = np.argwhere(g2 == 3)[0]
    ax.text(sc, sr, "S", color="#22c55e", ha="center", va="center", fontsize=6.8, fontweight="bold", zorder=5)
    ax.text(gc, gr, "G", color="#ef4444", ha="center", va="center", fontsize=6.8, fontweight="bold", zorder=5)

    ax.set_title(f"{title}\nMax/Med = {max_med:.2f}x", fontsize=8.4, fontweight="bold", pad=3.5)
    ax.set_xticks([]); ax.set_yticks([])
    return im


@torch.no_grad()
def main() -> None:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    splits, _ = load_maze_dataset(DATA_PATH)
    sp = splits["test_ood_d50"].slice(128)
    xb = sp.tokens.to(DEVICE, dtype=torch.long)
    yb = sp.targets.to(DEVICE, dtype=torch.long)
    valid = yb != -100

    models_r0 = {a: load_ckpt(R0_ROOT / f"{a}_d128_h4_s42/checkpoint_best_val.pt") for a in CORE4_ARCHS}
    models_r8 = {a: load_ckpt(R8_ROOT / f"{a}_d128_h4_s42/checkpoint_best_val.pt") for a in CORE4_ARCHS}

    # Find an All-8-PASS ood_d50 maze where ouro-4x4 shows clean R0->R8 cleanup
    all_pass = torch.ones(len(xb), dtype=torch.bool, device=DEVICE)
    for d in (models_r0, models_r8):
        for m in d.values():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = m(xb).argmax(-1)
            all_pass &= ((p == yb) | (~valid)).all(-1)
    pass_idxs = torch.where(all_pass)[0].cpu().tolist()
    print(f"Found {len(pass_idxs)} All-8-PASS mazes in test_ood_d50[:128]: first 10 = {pass_idxs[:10]}", flush=True)
    chosen_idx = pass_idxs[0]

    x1 = xb[chosen_idx : chosen_idx + 1]
    g2 = sp.tokens[chosen_idx].numpy().reshape(15, 15)
    y2 = sp.targets[chosen_idx].numpy().reshape(15, 15)

    fig, axes = plt.subplots(4, 5, figsize=(13.8, 11.4), dpi=160)
    fig.subplots_adjust(left=0.055, right=0.91, top=0.90, bottom=0.03, wspace=0.14, hspace=0.30)

    im_ref = None
    for row_i, arch in enumerate(CORE4_ARCHS):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res0 = models_r0[arch](x1, return_states=True)
            res8 = models_r8[arch](x1, return_states=True)
        n0_l8  = res0["states"][7][0, :225].float().norm(dim=-1).cpu().numpy().reshape(15, 15)
        n8_l8  = res8["states"][7][0, :225].float().norm(dim=-1).cpu().numpy().reshape(15, 15)
        n0_l16 = res0["states"][15][0, :225].float().norm(dim=-1).cpu().numpy().reshape(15, 15)
        n8_l16 = res8["states"][15][0, :225].float().norm(dim=-1).cpu().numpy().reshape(15, 15)

        draw_gt(axes[row_i, 0], g2, y2, f"GT Maze (d=50 #{chosen_idx})" if row_i == 0 else "GT Shortest Path")
        draw_norm_map(axes[row_i, 1], g2, y2, n0_l8,  "L8 · R=0 (No Reg)")
        draw_norm_map(axes[row_i, 2], g2, y2, n8_l8,  "L8 · R=8 (Pure Reg)")
        draw_norm_map(axes[row_i, 3], g2, y2, n0_l16, "L16 · R=0 (No Reg)")
        im_ref = draw_norm_map(axes[row_i, 4], g2, y2, n8_l16, "L16 · R=8 (Pure Reg)")

        axes[row_i, 0].set_ylabel(arch, fontsize=11.0, fontweight="bold", labelpad=8)

    cbar_ax = fig.add_axes([0.928, 0.14, 0.016, 0.70])
    cbar = fig.colorbar(im_ref, cax=cbar_ax)
    cbar.set_label("Relative Corridor L2 Norm  (||h|| / Median Corridor ||h||)", fontsize=9.8, fontweight="bold")

    fig.suptitle(
        f"2D Corridor L2 Norm Maps: static_wall R=0 vs R=8 (All-8-PASS test_ood_d50 #{chosen_idx} · Cyan dots = GT Shortest Path)",
        fontsize=12.0,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
