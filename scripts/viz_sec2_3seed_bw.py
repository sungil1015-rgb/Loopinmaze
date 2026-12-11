#!/usr/bin/env python3
"""Generate a publication-grade pure black-and-white 3-panel summary figure for Section 2
(8 models, 3-seed mean ± std from outputs/analysis/md_all_3seed_summary.json).

Panels:
  (a) SharedWall L8 F1 (%) — Layer-invariant shared basis across L1..L16
  (b) L16 Wall-Only Full-Maze Exact Match (%) — Post-convergence wall memory quality (test_id & 19x19)
  (c) L8 Wall-8 MeanPool (dim D) Zero-Shot Transfer to 19x19 (F1 %) — Fair dim + size invariance

Output:
  - outputs/analysis/reg8_mech_viz/fig0_sec2_8model_3seed_bw.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IN_JSON = ROOT / "outputs/analysis/md_all_3seed_summary.json"
OUT_PNG = ROOT / "outputs/analysis/reg8_mech_viz/fig0_sec2_8model_3seed_bw.png"

MODELS = [
    ("ouro-1x16_d128", "1x16\n0.21M", True),
    ("ouro-2x8_d128",  "2x8\n0.43M",  True),
    ("ouro-4x4_d128",  "4x4\n0.85M",  True),
    ("ouro-1x16_d512", "1x16\n3.22M", True),
    ("ouro-2x8_d384",  "2x8\n3.54M",  True),
    ("basis2-16_d128", "basis2\n0.43M", False),
    ("deep-16_d64",    "deep\n0.85M", False),
    ("deep-16_d128",   "deep\n3.41M", False),
]


def main() -> None:
    d = json.loads(IN_JSON.read_text())["probes_100k"]
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2), dpi=180)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.20, wspace=0.22)

    x = np.arange(len(MODELS))
    x_labels = [m[1] for m in MODELS]
    is_loop = [m[2] for m in MODELS]

    def style_ax(ax: plt.Axes, title: str, ylabel: str, ymax: float) -> None:
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10, color="#111111")
        ax.set_ylabel(ylabel, fontsize=9.2, fontweight="bold", color="#111111")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.3, color="#111111")
        ax.set_ylim(0, ymax)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.7, color="#bbbbbb", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axvline(4.5, color="#111111", linestyle="--", linewidth=1.1, zorder=4)
        ax.text(2.0, ymax * 0.94, "Strict Loop (5 models)", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#ffffff", edgecolor="#111111", linewidth=0.7))
        ax.text(6.0, ymax * 0.94, "Non-Loop (3)", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#f5f5f5", edgecolor="#666666", linewidth=0.7))

    # --- Panel (a): SharedWall L8 F1 (%) ---
    ax = axes[0]
    means = [d[k]["shared_wall_L8"]["mean"] for k, _, _ in MODELS]
    stds  = [d[k]["shared_wall_L8"]["std"]  for k, _, _ in MODELS]
    for i, (m, s, lp) in enumerate(zip(means, stds, is_loop)):
        ax.bar(
            i, m, width=0.62,
            color="#1c1c1c" if lp else "#e8e8e8",
            edgecolor="#111111", linewidth=1.0,
            hatch=None if lp else "///",
            yerr=s, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#111111"},
            zorder=3,
        )
        ax.text(i, m + s + 1.6, f"{m:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold" if lp else "normal", color="#111111")
    style_ax(ax, "(a) SharedWall L8 F1 (Single Head L1..L16)", "Cell F1 (%)", 95)

    # --- Panel (b): L16 Wall-Only Full-Maze Exact Match (%) — test_id & 19x19 ---
    ax = axes[1]
    id_m = [d[k]["L16_concat_id_ex"]["mean"] for k, _, _ in MODELS]
    id_s = [d[k]["L16_concat_id_ex"]["std"]  for k, _, _ in MODELS]
    z_m  = [d[k]["L16_concat_19_ex"]["mean"] for k, _, _ in MODELS]
    z_s  = [d[k]["L16_concat_19_ex"]["std"]  for k, _, _ in MODELS]
    w = 0.36
    for i in range(len(MODELS)):
        lp = is_loop[i]
        ax.bar(
            i - w / 2, id_m[i], width=w,
            color="#1c1c1c" if lp else "#cccccc",
            edgecolor="#111111", linewidth=0.9,
            hatch=None if lp else "///",
            yerr=id_s[i], capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#111111"},
            zorder=3, label="15x15 test_id" if i == 0 else None,
        )
        ax.bar(
            i + w / 2, z_m[i], width=w,
            color="#7a7a7a" if lp else "#ffffff",
            edgecolor="#111111", linewidth=0.9,
            hatch=None if lp else "...",
            yerr=z_s[i], capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#111111"},
            zorder=3, label="19x19 zero-shot" if i == 0 else None,
        )
        ax.text(i - w / 2, id_m[i] + id_s[i] + 1.3, f"{id_m[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if lp else "normal", color="#111111")
        if z_m[i] >= 1.0:
            x_off = (i + w / 2 - 0.05) if i == 4 else (i + w / 2)
            ax.text(x_off, z_m[i] + z_s[i] + 1.3, f"{z_m[i]:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#333333")
        elif not lp:
            ax.text(i + w / 2 + 0.03, z_m[i] + z_s[i] + 1.3, f"{z_m[i]:.1f}", ha="center", va="bottom", fontsize=6.7, color="#444444")
    style_ax(ax, "(b) L16 Wall-Only Full-Maze Exact (Post-Conv.)", "Full-Maze Exact Match (%)", 72)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.85), frameon=True, facecolor="#ffffff", edgecolor="#999999", fontsize=7.6)

    # --- Panel (c): L8 Wall-8 MeanPool (dim D) -> 19x19 Zero-Shot Transfer ---
    ax = axes[2]
    means = [d[k]["L8_mean_D_19_f1"]["mean"] for k, _, _ in MODELS]
    stds  = [d[k]["L8_mean_D_19_f1"]["std"]  for k, _, _ in MODELS]
    for i, (m, s, lp) in enumerate(zip(means, stds, is_loop)):
        ax.bar(
            i, m, width=0.62,
            color="#1c1c1c" if lp else "#e8e8e8",
            edgecolor="#111111", linewidth=1.0,
            hatch=None if lp else "///",
            yerr=s, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#111111"},
            zorder=3,
        )
        ax.text(i, m + s + 1.4, f"{m:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold" if lp else "normal", color="#111111")
    style_ax(ax, "(c) L8 Wall-8 MeanPool (dim D) -> 19x19 Transfer", "Zero-Shot 19x19 Cell F1 (%)", 75)

    fig.suptitle(
        "Loop vs Non-Loop Wall Register Separation Across Parameter Scales (0.21M - 3.54M, 3-Seed Mean ± Std)",
        fontsize=12.4, fontweight="bold", color="#111111", y=0.955,
    )
    fig.text(
        0.5, 0.035,
        "Solid black/gray = Strict Loop (5 models); Hatched/white = Non-Loop controls (basis2-16, deep-16 d64, deep-16 d128). Zero corridor vectors used in all probes.",
        ha="center", va="center", fontsize=8.6, color="#444444", style="italic",
    )

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
