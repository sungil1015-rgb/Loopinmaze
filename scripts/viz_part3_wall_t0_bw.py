#!/usr/bin/env python3
"""Generate publication-grade pure black-and-white 3-panel summary figure for Part III
(8 models, 0.21M-3.54M, 3-seed mean ± std under wall_target=0 vs baseline wall_target=-100).

Panels:
  (a) L16 Wall Output-Axis Collapse (E_out % on ood_d58): baseline (-100) vs wall_target=0
      -> Untied deep-16 collapses 95.5-96.8% onto 1D output axis; Strict Loop keeps 62-87% null-space!
  (b) Causal Wall Reliance under wall_target=0 (Mean-Ablate @L8 |ΔExact| %p on ood_d58)
      -> All 5 Loop models still rely on wall memory (-8.3 to -43.8%p); BOTH deep-16 vanish (-1.2%p)!
  (c) SharedWall L8 F1 (%) & L16 Wall-Only Exact (%) under wall_target=0
      -> Exact HTML Sec 2 step-function survives 100% under full-grid supervision!

Output:
  - outputs/analysis/reg8_mech_viz/fig4_wall_t0_dual_state_bw.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WT0_JSON = ROOT / "outputs/analysis/wall_t0_html_3seed_summary.json"
DS_JSON = ROOT / "outputs/analysis/dual_state_2d_3seed_summary.json"
OUT_PNG = ROOT / "outputs/analysis/reg8_mech_viz/fig4_wall_t0_dual_state_bw.png"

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
    wt0 = json.loads(WT0_JSON.read_text())["100k_wall_t0"]
    ds = json.loads(DS_JSON.read_text())
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=180)
    fig.subplots_adjust(left=0.048, right=0.985, top=0.80, bottom=0.20, wspace=0.23)

    x = np.arange(len(MODELS))
    x_labels = [m[1] for m in MODELS]
    is_loop = [m[2] for m in MODELS]

    def style_ax(ax: plt.Axes, title: str, ylabel: str, ymax: float, tag_y_frac: float = 0.96) -> None:
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=10, color="#111111")
        ax.set_ylabel(ylabel, fontsize=9.1, fontweight="bold", color="#111111")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.1, color="#111111")
        ax.set_ylim(0, ymax)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.7, color="#bbbbbb", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.axvline(4.5, color="#111111", linestyle="--", linewidth=1.1, zorder=4)
        ax.text(2.0, ymax * tag_y_frac, "Strict Loop (5)", ha="center", va="top", fontsize=8.1, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="square,pad=0.20", facecolor="#ffffff", edgecolor="#111111", linewidth=0.7))
        ax.text(6.0, ymax * tag_y_frac, "Non-Loop (3)", ha="center", va="top", fontsize=8.1, fontweight="bold", color="#333333",
                bbox=dict(boxstyle="square,pad=0.20", facecolor="#f5f5f5", edgecolor="#666666", linewidth=0.7))

    # --- Panel (a): L16 Wall E_out (%) on ood_d58 — baseline (-100) vs wall_target=0 ---
    ax = axes[0]
    bl_m = [ds["proof1_global_d58"][k]["E_out1_wall_pct"][15]["mean"] for k, _, _ in MODELS]
    bl_s = [ds["proof1_global_d58"][k]["E_out1_wall_pct"][15]["std"]  for k, _, _ in MODELS]
    wt_m = [wt0[k]["part3"]["d58_Eout_W16"]["mean"] for k, _, _ in MODELS]
    wt_s = [wt0[k]["part3"]["d58_Eout_W16"]["std"]  for k, _, _ in MODELS]
    w = 0.37
    for i in range(len(MODELS)):
        lp = is_loop[i]
        ax.bar(
            i - w / 2, bl_m[i], width=w,
            color="#d9d9d9" if lp else "#ffffff",
            edgecolor="#111111", linewidth=0.85,
            hatch=None if lp else "...",
            yerr=bl_s[i], capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#444444"},
            zorder=3, label="wall_target = -100" if i == 0 else None,
        )
        ax.bar(
            i + w / 2, wt_m[i], width=w,
            color="#1c1c1c" if lp else "#8c8c8c",
            edgecolor="#111111", linewidth=0.95,
            hatch=None if lp else "///",
            yerr=wt_s[i], capsize=2.2, error_kw={"elinewidth": 1.0, "ecolor": "#111111"},
            zorder=3, label="wall_target = 0 (100% sup.)" if i == 0 else None,
        )
        ax.text(i + w / 2, wt_m[i] + wt_s[i] + 1.8, f"{wt_m[i]:.1f}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color="#111111")
    style_ax(ax, "(a) L16 Wall Output-Axis Energy (ood_d58)", "Wall E_out (%)  [Lower = More Null-Space]", 120)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.86), frameon=True, facecolor="#ffffff", edgecolor="#999999", fontsize=7.5)

    # --- Panel (b): Mean-Ablate @L8 Causal Drop (|ΔExact| %p on ood_d58) under wall_target=0 ---
    ax = axes[1]
    ma_m = [abs(wt0[k]["part3"]["causal_d58"]["mean_ablate_L8_dEx"]["mean"]) for k, _, _ in MODELS]
    ma_s = [wt0[k]["part3"]["causal_d58"]["mean_ablate_L8_dEx"]["std"] for k, _, _ in MODELS]
    for i, (m, s, lp) in enumerate(zip(ma_m, ma_s, is_loop)):
        ax.bar(
            i, m, width=0.60,
            color="#1c1c1c" if lp else "#e6e6e6",
            edgecolor="#111111", linewidth=1.0,
            hatch=None if lp else "///",
            yerr=s, capsize=3, error_kw={"elinewidth": 1.0, "ecolor": "#111111"},
            zorder=3,
        )
        ax.text(i, m + s + 1.6, f"-{m:.1f}", ha="center", va="bottom",
                fontsize=7.7, fontweight="bold" if lp else "normal", color="#111111")
    style_ax(ax, "(b) Wall Causal Reliance (wall_target=0)", "Mean-Ablate @L8 Drop |ΔExact| (%p)", 72)
    ax.annotate("Untied: ~0\n(vanished)", xy=(6.5, 5.0), xytext=(6.55, 26),
                ha="center", fontsize=7.8, fontweight="bold", color="#222222",
                arrowprops=dict(arrowstyle="->", color="#222222", lw=0.95),
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#ffffff", edgecolor="#555555", lw=0.7))

    # --- Panel (c): wall_target=0 SharedWall L8 F1 & L16 Wall-Only Exact (test_id) ---
    ax = axes[2]
    sh_m = [wt0[k]["shared_wall_L8"]["mean"] for k, _, _ in MODELS]
    sh_s = [wt0[k]["shared_wall_L8"]["std"]  for k, _, _ in MODELS]
    ex_m = [wt0[k]["wall2corr"]["L16"]["wall8_concat_8D"]["test_id"]["exact"]["mean"] for k, _, _ in MODELS]
    ex_s = [wt0[k]["wall2corr"]["L16"]["wall8_concat_8D"]["test_id"]["exact"]["std"]  for k, _, _ in MODELS]
    for i in range(len(MODELS)):
        lp = is_loop[i]
        ax.bar(
            i - w / 2, sh_m[i], width=w,
            color="#1c1c1c" if lp else "#cccccc",
            edgecolor="#111111", linewidth=0.95,
            hatch=None if lp else "///",
            yerr=sh_s[i], capsize=2.2, error_kw={"elinewidth": 0.95, "ecolor": "#111111"},
            zorder=3, label="SharedWall L8 F1 (%)" if i == 0 else None,
        )
        ax.bar(
            i + w / 2, ex_m[i], width=w,
            color="#7f7f7f" if lp else "#ffffff",
            edgecolor="#111111", linewidth=0.95,
            hatch=None if lp else "...",
            yerr=ex_s[i], capsize=2.2, error_kw={"elinewidth": 0.95, "ecolor": "#111111"},
            zorder=3, label="L16 Wall-Only Exact (%)" if i == 0 else None,
        )
        ax.text(i - w / 2, sh_m[i] + sh_s[i] + 1.6, f"{sh_m[i]:.0f}", ha="center", va="bottom",
                fontsize=7.2, fontweight="bold" if lp else "normal", color="#111111")
        ex_x = (i + w / 2 - 0.03) if i == 4 else (i + w / 2 + 0.04)
        ax.text(ex_x, ex_m[i] + ex_s[i] + 1.6, f"{ex_m[i]:.1f}", ha="center", va="bottom",
                fontsize=6.6, fontweight="bold" if lp else "normal", color="#222222")
    style_ax(ax, "(c) Wall Memory Preserved (wall_target=0)", "Score (%)", 104)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), frameon=True, facecolor="#ffffff", edgecolor="#999999", fontsize=7.3)

    fig.suptitle(
        "Full-Grid Supervision Control (wall_target = 0, All 225 Tokens Supervised): Loop vs Non-Loop (3-Seed Mean ± Std)",
        fontsize=12.1, fontweight="bold", color="#111111", y=0.955,
    )
    fig.text(
        0.5, 0.032,
        "Every model achieves 100.0% wall-as-0 accuracy under wall_target=0. Untied deep-16 crushes 96-98% wall energy into the 1D output axis (causal drop -1.2%p), while Strict Loop retains 62-87% null-space memory.",
        ha="center", va="center", fontsize=8.4, color="#444444", style="italic",
    )

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
