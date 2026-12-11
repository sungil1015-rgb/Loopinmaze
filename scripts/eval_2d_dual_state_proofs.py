#!/usr/bin/env python3
"""Unified 3-Seed Verification for the 2D Maze LSTM Dual-State (h_t, c_t) Hypothesis.

Executes Proofs (1), (2), and (3) using existing 2D 100k checkpoints (ZERO new training):

  Proof (1) — Role Decoupling (Visible h_t = Corridor vs Hidden Cell State c_t = Wall):
    - Output-subspace projection E_out (1D logit-diff & 2D out_proj row-space) vs null-space
    - Centered & raw effective rank (Roy-Vetterli eRank + Participation Ratio) of Wall vs Corridor
    - Wall/Corridor L2 norm ratio across L1..L16
    - Conveyor-belt persistence: adjacent Cos(l, l+1), relative step norm ||dx||/||x||,
      long-range Cos(L4, L12) & Cos(L8, L16) separately for Wall vs Corridor
    - 4-quadrant attention flow (C->C, C->W, W->C, W->W) across early/mid/late layers
    - Corridor offloading/cleanup (paired static_wall vs global): corridor Max/Med norm outlier,
      L16 logit margin, late fixed-point velocity, and L16 corridor centered eRank & E_out

  Proof (2) — Active Causal Coupling (h_t <-> c_t, Refuting "Passive Mirror/Echo"):
    All interventions leave Corridor tokens 100% untouched at intervention points!
    - Wall-Freeze @L_k (k = 0, 2, 4, 6, 8, 10, 12, 14) on ood_d58[:512] and ood_d50[:512]
    - Wall-Rewind (L12 <- L4) & Wall-FastFwd (L4 <- L12, with intermediate Logit-Lens F1 @L6/L8)
    - Exact-Coordinate Shared-Wall Cross-Maze Swap @L4/@L8 & Per-Coordinate Wall Mean-Ablation @L4/@L8
    - Within-Maze Local Counterfactual Wall Steering @L4/@L8 (Delta = mean(W_on) - mean(W_off)):
        * off_plus_delta (W_off += Delta): measures off-path corridor 0->1 flips (total + spatial locality
          on a single patched off-path component vs unpatched off-path components!)
        * on_minus_delta (W_on -= Delta): measures on-path corridor 1->0 flips
        * Norm-matched orthogonal random direction controls (off_plus_rand, on_minus_rand)

  Proof (3) — Single-State (static_wall) Failure vs Dual-State (global) Reasoning Gains:
    - Test-time depth extrapolation K_eff = 16, 20, 24, 32, 48 on ood_d58[:1024] & zeroshot_19x19[:512]
      (+ fixed-point corridor drift ||h^(K+4) - h^(K)|| / ||h^(K)||)
    - Layer-by-layer Logit-Lens convergence (L2,4,6,8,10,12,14,16) on ood_d58[:1024]
    - Controlled Tree (0 cycles) vs Braided/Cycle (~6.2 cycles) exact-length comparison:
      full n=4,096 Exact% on test_tree_ood_d50 vs test_ood_d50, test_tree_id vs test_id, test_ood_d58
    - Full n=4,096 Topological Failure Taxonomy on test_ood_d58 (mutually exclusive & exhaustive):
        1. path_break          (S and G disconnected in pred==1; split into pure_fn_break / mixed_break)
        2. wrong_cycle_branch  (S-G connected in pred==1, but misses >=1 true shortest-path cell)
        3. both_branches_cycle (Full shortest path lit, extra FP forms a cycle)
        4. dead_end_residue    (Full shortest path lit, acyclic extra FP spurs/noise)
      Reported for: all SW failures, rescued (SW_FAIL & GL_PASS), all GL failures, regressed (SW_PASS & GL_FAIL).

Usage:
  # Smoke test (1 model, seed 42, tiny sample counts):
  python scripts/eval_2d_dual_state_proofs.py --worker smoke

  # Full 3-seed parallel run (3 GPUs simultaneously):
  CUDA_VISIBLE_DEVICES=0 python scripts/eval_2d_dual_state_proofs.py --worker seed --seed 0 &
  CUDA_VISIBLE_DEVICES=1 python scripts/eval_2d_dual_state_proofs.py --worker seed --seed 42 &
  CUDA_VISIBLE_DEVICES=2 python scripts/eval_2d_dual_state_proofs.py --worker seed --seed 123 &
  wait
  python scripts/eval_2d_dual_state_proofs.py --worker merge
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.config import ModelConfig
from loopinmaze.data import MazeSplit, load_maze_dataset
from loopinmaze.model import LoopedMazeTransformer, build_model

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_PATH = ROOT / "data/maze15_master_100k.pt"
PART_DIR = ROOT / "outputs/analysis/dual_state_2d_parts"
OUT_JSON = ROOT / "outputs/analysis/dual_state_2d_3seed_summary.json"
SEEDS = [0, 42, 123]

GLOBAL_MODELS = [
    "ouro-1x16_d128",
    "ouro-2x8_d128",
    "ouro-4x4_d128",
    "ouro-1x16_d512",
    "ouro-2x8_d384",
    "basis2-16_d128",
    "deep-16_d64",
    "deep-16_d128",
]

PAIRED_MODELS = [
    "ouro-1x16_d128",
    "ouro-2x8_d128",
    "ouro-4x4_d128",
    "ouro-1x16_d512",
    "ouro-2x8_d384",
    "deep-16_d128",
]

LOOPED_PAIRED = [
    "ouro-1x16_d128",
    "ouro-2x8_d128",
    "ouro-4x4_d128",
    "ouro-1x16_d512",
    "ouro-2x8_d384",
]


def ckpt_path_for(name: str, mode: str, seed: int) -> Path:
    assert mode in ("global", "static_wall")
    if mode == "global":
        if name in ("ouro-1x16_d128", "ouro-2x8_d128", "ouro-4x4_d128", "deep-16_d128"):
            arch = name.replace("_d128", "")
            return ROOT / f"outputs/maze15_master_100k/{arch}_d128_h4_s{seed}/checkpoint_best_val.pt"
        if name == "ouro-1x16_d512":
            return ROOT / f"outputs/maze15_master_100k_regctrl/ouro-1x16_d512_h16_s{seed}/checkpoint_best_val.pt"
        if name == "ouro-2x8_d384":
            return ROOT / f"outputs/maze15_master_100k_regctrl/ouro-2x8_d384_h12_s{seed}/checkpoint_best_val.pt"
        if name == "basis2-16_d128":
            return ROOT / f"outputs/maze15_master_100k_regctrl/basis2-16_d128_h4_s{seed}/checkpoint_best_val.pt"
        if name == "deep-16_d64":
            return ROOT / f"outputs/maze15_master_100k_regctrl/deep-16_d64_h2_s{seed}/checkpoint_best_val.pt"
    else:
        if name in ("ouro-1x16_d128", "ouro-2x8_d128", "ouro-4x4_d128", "deep-16_d128"):
            arch = name.replace("_d128", "")
            unified = ROOT / f"outputs/maze15_master_100k_static_wall/{arch}_d128_h4_s{seed}/checkpoint_best_val.pt"
            if unified.exists() or seed == 42:
                return unified
            return ROOT / f"outputs/maze15_master_100k_static_wall_s{seed}/{arch}_d128_h4_s{seed}/checkpoint_best_val.pt"
        if name == "ouro-1x16_d512":
            return ROOT / f"outputs/maze15_master_100k_regctrl_sw/ouro-1x16_d512_h16_s{seed}/checkpoint_best_val.pt"
        if name == "ouro-2x8_d384":
            return ROOT / f"outputs/maze15_master_100k_regctrl_sw/ouro-2x8_d384_h12_s{seed}/checkpoint_best_val.pt"
    raise ValueError(f"Unknown model/mode: {name}, {mode}")


def load_ckpt(path: Path) -> nn.Module:
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = build_model(ModelConfig.from_dict(ck["model_config"])).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m


def get_layer_seq(model: nn.Module) -> list[nn.Module]:
    if isinstance(model, LoopedMazeTransformer):
        return [blk for _ in range(model.K_max) for blk in model.layers]
    return list(model.layers)


def spectral_erank_and_pr(X: torch.Tensor, centered: bool = True) -> tuple[float, float]:
    """Compute Roy-Vetterli Effective Rank (singular-value entropy) & Participation Ratio in float64."""
    Xf = X.to(dtype=torch.float64)
    if centered:
        Xf = Xf - Xf.mean(dim=0, keepdim=True)
    cov = Xf.T @ Xf  # (D, D)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    lam_sum = float(eigvals.sum().item())
    if lam_sum <= 1e-18:
        return 0.0, 0.0
    pr = (lam_sum * lam_sum) / float((eigvals * eigvals).sum().item() + 1e-30)
    sv = torch.sqrt(eigvals)
    p = sv / (sv.sum() + 1e-30)
    p = p[p > 1e-12]
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    return round(erank, 2), round(pr, 2)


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


# ==============================================================================
# PROOF (1): Role Decoupling (Visible h_t vs Hidden Cell State c_t) & Offloading
# ==============================================================================
@torch.no_grad()
def eval_proof1_one(model: nn.Module, sp: MazeSplit, n_samples: int, compute_attn_flow: bool = True) -> dict[str, Any]:
    sub = sp.slice(n_samples)
    N, S = sub.tokens.shape
    D = model.cfg.dim
    W = model.out_proj.weight.detach().float()  # (2, D)
    v_diff = F.normalize(W[1] - W[0], dim=0)    # (D,)
    Q_row, _ = torch.linalg.qr(W.T)             # (D, 2) orthonormal basis of out_proj row-space
    g_norm = model.norm.weight.detach().float() # (D,)
    v_eff_pre = F.normalize((W[1] - W[0]) * g_norm, dim=0)

    # Collect L0..L16 states (on CPU float32 for SVD at L4, L8, L12, L16; compute stats on GPU per batch)
    H_keep = {l: torch.empty((N, S, D), dtype=torch.float32) for l in (4, 8, 12, 16)}

    e_out1_c = np.zeros(16, dtype=np.float64)
    e_out1_w = np.zeros(16, dtype=np.float64)
    e_out2_c = np.zeros(16, dtype=np.float64)
    e_out2_w = np.zeros(16, dtype=np.float64)
    e_pre1_c = np.zeros(16, dtype=np.float64)
    e_pre1_w = np.zeros(16, dtype=np.float64)
    norm_c = np.zeros(16, dtype=np.float64)
    norm_w = np.zeros(16, dtype=np.float64)

    # Conveyor belt: L1..L15 -> L2..L16
    adj_cos_c = np.zeros(15, dtype=np.float64)
    adj_cos_w = np.zeros(15, dtype=np.float64)
    step_rel_c = np.zeros(15, dtype=np.float64)
    step_rel_w = np.zeros(15, dtype=np.float64)
    cos_4_12_c = 0.0
    cos_4_12_w = 0.0
    cos_8_16_c = 0.0
    cos_8_16_w = 0.0

    # Corridor offloading metrics
    corr_max_med = np.zeros(16, dtype=np.float64)
    l16_logit_margin_sum = 0.0
    l16_logit_margin_cnt = 0

    # 4-quadrant attention flow per layer: C->C, C->W, W->C, W->W
    aflow = {k: np.zeros(16, dtype=np.float64) for k in ("c2c", "c2w", "w2c", "w2w")}

    n_c_tot = 0
    n_w_tot = 0
    bs = 64

    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        B = xb.shape[0]
        is_w = (xb == 0)
        is_c = ~is_w
        nc_b = int(is_c.sum().item())
        nw_b = int(is_w.sum().item())
        n_c_tot += nc_b
        n_w_tot += nw_b

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = model(xb, return_states=True, return_attn=compute_attn_flow)
        states = [h[:, :S].float() for h in res["states"]]  # length 16: L1..L16
        logits = res["logits"].float()  # (B, S, 2)
        margin = (logits[..., 1] - logits[..., 0]).abs()[is_c]
        l16_logit_margin_sum += float(margin.sum().item())
        l16_logit_margin_cnt += nc_b

        for l_idx in range(16):
            h = states[l_idx]  # (B, S, D)
            if (l_idx + 1) in H_keep:
                H_keep[l_idx + 1][st:en] = h.cpu()

            # Pre-norm L2 norm & pre-norm v_eff projection
            hn = h.norm(dim=-1)  # (B, S)
            norm_c[l_idx] += float(hn[is_c].sum().item())
            norm_w[l_idx] += float(hn[is_w].sum().item())

            pre_proj1 = ((h @ v_eff_pre) ** 2) / (hn * hn + 1e-12)
            e_pre1_c[l_idx] += float(pre_proj1[is_c].sum().item())
            e_pre1_w[l_idx] += float(pre_proj1[is_w].sum().item())

            # Post-norm projection onto out_proj 1D diff axis and 2D row space
            with torch.no_grad():
                h_post = model.norm(h.to(model.norm.weight.dtype)).float()
            hpn2 = (h_post * h_post).sum(dim=-1) + 1e-12
            proj1 = ((h_post @ v_diff) ** 2) / hpn2
            proj2 = ((h_post @ Q_row) ** 2).sum(dim=-1) / hpn2
            e_out1_c[l_idx] += float(proj1[is_c].sum().item())
            e_out1_w[l_idx] += float(proj1[is_w].sum().item())
            e_out2_c[l_idx] += float(proj2[is_c].sum().item())
            e_out2_w[l_idx] += float(proj2[is_w].sum().item())

            # Corridor Max/Med outlier ratio per maze
            for bi in range(B):
                cn = hn[bi][is_c[bi]]
                corr_max_med[l_idx] += float(cn.max().item() / (cn.median().item() + 1e-6))

            # Conveyor belt adjacent transitions
            if l_idx > 0:
                h_prev = states[l_idx - 1]
                cos = F.cosine_similarity(h_prev, h, dim=-1)
                srel = (h - h_prev).norm(dim=-1) / (h_prev.norm(dim=-1) + 1e-6)
                adj_cos_c[l_idx - 1] += float(cos[is_c].sum().item())
                adj_cos_w[l_idx - 1] += float(cos[is_w].sum().item())
                step_rel_c[l_idx - 1] += float(srel[is_c].sum().item())
                step_rel_w[l_idx - 1] += float(srel[is_w].sum().item())

            # 4-quadrant attention flow
            if compute_attn_flow:
                aw = res["attns"][l_idx].float().mean(dim=1)  # (B, S, S)
                for bi in range(B):
                    cm = is_c[bi]
                    wm = is_w[bi]
                    ac = aw[bi][cm]  # (Nc, S)
                    aw_q = aw[bi][wm]  # (Nw, S)
                    aflow["c2c"][l_idx] += float(ac[:, cm].sum(dim=-1).mean().item())
                    aflow["c2w"][l_idx] += float(ac[:, wm].sum(dim=-1).mean().item())
                    aflow["w2c"][l_idx] += float(aw_q[:, cm].sum(dim=-1).mean().item())
                    aflow["w2w"][l_idx] += float(aw_q[:, wm].sum(dim=-1).mean().item())

        # Long-range state persistence: L4->L12 (idx 3 -> 11) and L8->L16 (idx 7 -> 15)
        c412 = F.cosine_similarity(states[3], states[11], dim=-1)
        c816 = F.cosine_similarity(states[7], states[15], dim=-1)
        cos_4_12_c += float(c412[is_c].sum().item())
        cos_4_12_w += float(c412[is_w].sum().item())
        cos_8_16_c += float(c816[is_c].sum().item())
        cos_8_16_w += float(c816[is_w].sum().item())

    # Spectral effective rank & PR at L4, L8, L12, L16 (pre-norm & post-norm centered/raw)
    tok_all = sub.tokens
    w_mask = (tok_all == 0)
    c_mask = ~w_mask
    erank_info: dict[str, Any] = {}
    for l in (4, 8, 12, 16):
        Hl = H_keep[l].to(DEVICE)
        Xc = Hl[c_mask]
        Xw = Hl[w_mask]
        er_c_cen, pr_c_cen = spectral_erank_and_pr(Xc, centered=True)
        er_w_cen, pr_w_cen = spectral_erank_and_pr(Xw, centered=True)
        er_c_raw, _ = spectral_erank_and_pr(Xc, centered=False)
        er_w_raw, _ = spectral_erank_and_pr(Xw, centered=False)
        # Also post-norm centered eRank
        with torch.no_grad():
            Xc_p = model.norm(Xc.to(model.norm.weight.dtype)).float()
            Xw_p = model.norm(Xw.to(model.norm.weight.dtype)).float()
        er_cp_cen, pr_cp_cen = spectral_erank_and_pr(Xc_p, centered=True)
        er_wp_cen, pr_wp_cen = spectral_erank_and_pr(Xw_p, centered=True)
        erank_info[f"L{l}"] = {
            "corr_erank_cen": er_c_cen,
            "wall_erank_cen": er_w_cen,
            "corr_erank_cen_frac": round(er_c_cen / D * 100.0, 2),
            "wall_erank_cen_frac": round(er_w_cen / D * 100.0, 2),
            "corr_pr_cen": pr_c_cen,
            "wall_pr_cen": pr_w_cen,
            "corr_erank_raw": er_c_raw,
            "wall_erank_raw": er_w_raw,
            "corr_post_erank_cen": er_cp_cen,
            "wall_post_erank_cen": er_wp_cen,
            "corr_post_pr_cen": pr_cp_cen,
            "wall_post_pr_cen": pr_wp_cen,
        }

    # Summarize per-layer curves cleanly
    def pct_arr(arr: np.ndarray, denom: int) -> list[float]:
        return [round(float(x / denom * 100.0), 2) for x in arr]

    def mean_arr(arr: np.ndarray, denom: int, dec: int = 3) -> list[float]:
        return [round(float(x / denom), dec) for x in arr]

    e1c = pct_arr(e_out1_c, n_c_tot)
    e1w = pct_arr(e_out1_w, n_w_tot)
    e2c = pct_arr(e_out2_c, n_c_tot)
    e2w = pct_arr(e_out2_w, n_w_tot)
    epc = pct_arr(e_pre1_c, n_c_tot)
    epw = pct_arr(e_pre1_w, n_w_tot)
    nc_l = mean_arr(norm_c, n_c_tot, 2)
    nw_l = mean_arr(norm_w, n_w_tot, 2)
    w_over_c_norm = [round(nw_l[i] / max(nc_l[i], 1e-6), 3) for i in range(16)]
    acos_c = mean_arr(adj_cos_c, n_c_tot, 4)
    acos_w = mean_arr(adj_cos_w, n_w_tot, 4)
    srel_c = mean_arr(step_rel_c, n_c_tot, 4)
    srel_w = mean_arr(step_rel_w, n_w_tot, 4)
    cmm = mean_arr(corr_max_med, N, 3)

    aflow_out = {}
    if compute_attn_flow:
        for k in ("c2c", "c2w", "w2c", "w2w"):
            per_l = [round(float(x / N * 100.0), 2) for x in aflow[k]]
            aflow_out[k] = {
                "per_layer": per_l,
                "L1_4": round(float(np.mean(per_l[0:4])), 2),
                "L5_8": round(float(np.mean(per_l[4:8])), 2),
                "L9_12": round(float(np.mean(per_l[8:12])), 2),
                "L13_16": round(float(np.mean(per_l[12:16])), 2),
                "mean_all": round(float(np.mean(per_l)), 2),
            }

    return {
        "dim": D,
        "E_out1_corr_pct": e1c,
        "E_out1_wall_pct": e1w,
        "E_out2_corr_pct": e2c,
        "E_out2_wall_pct": e2w,
        "E_pre1_corr_pct": epc,
        "E_pre1_wall_pct": epw,
        "norm_corr": nc_l,
        "norm_wall": nw_l,
        "wall_over_corr_norm": w_over_c_norm,
        "erank": erank_info,
        "conveyor": {
            "adj_cos_corr": acos_c,
            "adj_cos_wall": acos_w,
            "adj_cos_corr_L4_15": round(float(np.mean(acos_c[3:])), 4),
            "adj_cos_wall_L4_15": round(float(np.mean(acos_w[3:])), 4),
            "step_rel_corr": srel_c,
            "step_rel_wall": srel_w,
            "step_rel_corr_L12_15": round(float(np.mean(srel_c[11:])), 4),
            "step_rel_wall_L12_15": round(float(np.mean(srel_w[11:])), 4),
            "cos_L4_L12_corr": round(cos_4_12_c / n_c_tot, 4),
            "cos_L4_L12_wall": round(cos_4_12_w / n_w_tot, 4),
            "cos_L8_L16_corr": round(cos_8_16_c / n_c_tot, 4),
            "cos_L8_L16_wall": round(cos_8_16_w / n_w_tot, 4),
        },
        "offloading": {
            "corr_max_med_per_layer": cmm,
            "corr_max_med_mean": round(float(np.mean(cmm)), 3),
            "corr_max_med_L16": cmm[-1],
            "l16_logit_margin": round(l16_logit_margin_sum / max(1, l16_logit_margin_cnt), 3),
            "corr_step_rel_L12_15": round(float(np.mean(srel_c[11:])), 4),
        },
        "attn_flow": aflow_out,
    }


# ==============================================================================
# PROOF (2): Active Causal Coupling (Wall Freeze, Time-Warp, X-Swap, Local Delta)
# ==============================================================================
def build_local_wall_masks(tokens_cpu: torch.Tensor, targets_cpu: torch.Tensor, g: int) -> dict[str, torch.Tensor]:
    """Precompute exact spatial wall/corridor masks for within-maze local counterfactual steering.

    Returns boolean tensors of shape (N, S):
      - w_on:             walls 4-adjacent to ground-truth path (y == 1)
      - w_off:            walls 4-adjacent to off-path corridors (y == 0) AND NOT adjacent to y == 1
      - c_off_adj_woff:   off-path corridors 4-adjacent to w_off
      - w_off_comp:       walls strictly bordering ONE selected off-path connected component (for locality test!)
      - c_off_comp:       off-path corridors inside that selected component
      - c_off_other:      off-path corridors OUTSIDE that selected component (not adjacent to w_off_comp)
    """
    N, S = tokens_cpu.shape
    tok2 = tokens_cpu.view(N, g, g).numpy()
    tgt2 = targets_cpu.view(N, g, g).numpy()

    w_on = np.zeros((N, g, g), dtype=bool)
    w_off = np.zeros((N, g, g), dtype=bool)
    c_off_adj = np.zeros((N, g, g), dtype=bool)
    w_off_comp = np.zeros((N, g, g), dtype=bool)
    c_off_comp = np.zeros((N, g, g), dtype=bool)
    c_off_other = np.zeros((N, g, g), dtype=bool)

    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for i in range(N):
        t = tok2[i]
        y = tgt2[i]
        is_w = (t == 0)
        is_on = (y == 1)
        is_off = (y == 0)

        # 4-adjacency via shifted masks
        adj_on = np.zeros((g, g), dtype=bool)
        adj_off = np.zeros((g, g), dtype=bool)
        adj_on[1:, :] |= is_on[:-1, :]
        adj_on[:-1, :] |= is_on[1:, :]
        adj_on[:, 1:] |= is_on[:, :-1]
        adj_on[:, :-1] |= is_on[:, 1:]

        adj_off[1:, :] |= is_off[:-1, :]
        adj_off[:-1, :] |= is_off[1:, :]
        adj_off[:, 1:] |= is_off[:, :-1]
        adj_off[:, :-1] |= is_off[:, 1:]

        won = is_w & adj_on
        woff = is_w & adj_off & (~adj_on)
        w_on[i] = won
        w_off[i] = woff

        # Off-path corridors adjacent to w_off
        adj_woff = np.zeros((g, g), dtype=bool)
        adj_woff[1:, :] |= woff[:-1, :]
        adj_woff[:-1, :] |= woff[1:, :]
        adj_woff[:, 1:] |= woff[:, :-1]
        adj_woff[:, :-1] |= woff[:, 1:]
        c_off_adj[i] = is_off & adj_woff

        # Find connected components of off-path corridors for spatial locality test
        vis = np.zeros((g, g), dtype=bool)
        comps: list[list[tuple[int, int]]] = []
        for r in range(g):
            for c in range(g):
                if is_off[r, c] and not vis[r, c]:
                    q = deque([(r, c)])
                    vis[r, c] = True
                    comp = []
                    while q:
                        cr, cc = q.popleft()
                        comp.append((cr, cc))
                        for dr, dc in dirs:
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < g and 0 <= nc < g and is_off[nr, nc] and not vis[nr, nc]:
                                vis[nr, nc] = True
                                q.append((nr, nc))
                    comps.append(comp)

        if len(comps) >= 2:
            # Pick the largest off-path component whose wall set doesn't cover all of woff
            comps.sort(key=len, reverse=True)
            # Prefer a medium-large component (size 4..25) so plenty of unpatched off-path corridors remain!
            chosen = None
            for cp in comps:
                if 4 <= len(cp) <= 25:
                    chosen = cp
                    break
            if chosen is None:
                chosen = comps[0]
            cmask = np.zeros((g, g), dtype=bool)
            for cr, cc in chosen:
                cmask[cr, cc] = True
            # Walls adjacent to this component AND in woff (so disjoint from on-path!)
            adj_cp = np.zeros((g, g), dtype=bool)
            adj_cp[1:, :] |= cmask[:-1, :]
            adj_cp[:-1, :] |= cmask[1:, :]
            adj_cp[:, 1:] |= cmask[:, :-1]
            adj_cp[:, :-1] |= cmask[:, 1:]
            wcp = woff & adj_cp
            # Other off-path corridors NOT in cmask and NOT adjacent to wcp
            adj_wcp = np.zeros((g, g), dtype=bool)
            adj_wcp[1:, :] |= wcp[:-1, :]
            adj_wcp[:-1, :] |= wcp[1:, :]
            adj_wcp[:, 1:] |= wcp[:, :-1]
            adj_wcp[:, :-1] |= wcp[:, 1:]
            other_off = is_off & (~cmask) & (~adj_wcp)
            if wcp.sum() >= 2 and other_off.sum() >= 4:
                w_off_comp[i] = wcp
                c_off_comp[i] = cmask & adj_wcp
                c_off_other[i] = other_off

    return {
        "w_on": torch.from_numpy(w_on.reshape(N, S)),
        "w_off": torch.from_numpy(w_off.reshape(N, S)),
        "c_off_adj_woff": torch.from_numpy(c_off_adj.reshape(N, S)),
        "w_off_comp": torch.from_numpy(w_off_comp.reshape(N, S)),
        "c_off_comp": torch.from_numpy(c_off_comp.reshape(N, S)),
        "c_off_other": torch.from_numpy(c_off_other.reshape(N, S)),
    }


@torch.no_grad()
def eval_proof2_one(
    model: nn.Module,
    sp: MazeSplit,
    n_samples: int,
    local_masks: dict[str, torch.Tensor],
    seed_rng: int = 42,
) -> dict[str, Any]:
    sub = sp.slice(n_samples)
    N, S = sub.tokens.shape
    D = model.cfg.dim
    seq = get_layer_seq(model)
    bs = 128

    # First pass: collect clean L0..L16 states at key checkpoints (0, 4, 8, 12, 16) + clean predictions + per-coord wall mean
    clean_preds = torch.empty((N, S), dtype=torch.long)
    clean_ok = torch.empty((N,), dtype=torch.bool)
    clean_lens_f1 = {l: [0.0, 0.0, 0.0] for l in (4, 6, 8, 12, 16)}  # tp, fp, fn
    # Per-coordinate wall mean at L4 & L8 (for zero-coordinate-confound mean ablation!)
    wall_sum_l4 = torch.zeros((S, D), dtype=torch.float64, device=DEVICE)
    wall_sum_l8 = torch.zeros((S, D), dtype=torch.float64, device=DEVICE)
    wall_cnt = torch.zeros((S, 1), dtype=torch.float64, device=DEVICE)

    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sub.targets[st:en].to(DEVICE, dtype=torch.long)
        is_w = (xb == 0)
        valid = yb != -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = model.token_embeddings(xb)
            for li, blk in enumerate(seq, start=1):
                x = blk(x, return_attn=False, attn_mask=None)
                if li == 4:
                    wall_sum_l4 += (x.float() * is_w.unsqueeze(-1)).double().sum(dim=0)
                elif li == 8:
                    wall_sum_l8 += (x.float() * is_w.unsqueeze(-1)).double().sum(dim=0)
                if li in clean_lens_f1:
                    pr = model.readout(x).argmax(dim=-1)
                    p1, y1 = (pr == 1) & valid, (yb == 1) & valid
                    clean_lens_f1[li][0] += float((p1 & y1).sum().item())
                    clean_lens_f1[li][1] += float((p1 & (~y1)).sum().item())
                    clean_lens_f1[li][2] += float(((~p1) & y1).sum().item())
            pr16 = model.readout(x).argmax(dim=-1)
        wall_cnt += is_w.double().sum(dim=0).unsqueeze(-1)
        clean_preds[st:en] = pr16.cpu()
        clean_ok[st:en] = ((pr16 == yb) | (~valid)).all(dim=-1).cpu()

    wall_mean_l4 = (wall_sum_l4 / wall_cnt.clamp_min(1.0)).float()  # (S, D)
    wall_mean_l8 = (wall_sum_l8 / wall_cnt.clamp_min(1.0)).float()  # (S, D)
    global_wall_mean_l4 = wall_sum_l4.sum(0) / wall_cnt.sum().clamp_min(1.0)
    global_wall_mean_l8 = wall_sum_l8.sum(0) / wall_cnt.sum().clamp_min(1.0)
    # Fallback for any rare coord that had 0 walls across N samples
    wall_mean_l4 = torch.where(wall_cnt > 0, wall_mean_l4, global_wall_mean_l4.float().unsqueeze(0))
    wall_mean_l8 = torch.where(wall_cnt > 0, wall_mean_l8, global_wall_mean_l8.float().unsqueeze(0))

    clean_exact = round(float(clean_ok.float().mean().item() * 100.0), 2)
    clean_lens_out = {
        f"L{l}": round(2.0 * v[0] / max(1.0, 2.0 * v[0] + v[1] + v[2]) * 100.0, 2)
        for l, v in clean_lens_f1.items()
    }

    # Helper: run a wall intervention across all N samples in batches
    def run_wall_interv(mode: str, param: int = 0) -> dict[str, Any]:
        ok_cnt = 0
        flip_num = 0
        flip_den = 0
        shared_swap_num = 0
        shared_swap_den = 0
        lens_f1 = {l: [0.0, 0.0, 0.0] for l in (6, 8, 12, 16)} if mode == "fastfwd_L4_from_L12" else None

        # Local counterfactual accumulators (evaluated on ALL mazes AND cleanly solved mazes!)
        loc = {
            "off_adj_flip_0to1_num": 0, "off_adj_flip_0to1_den": 0,
            "on_flip_1to0_num": 0, "on_flip_1to0_den": 0,
            "comp_flip_0to1_num": 0, "comp_flip_0to1_den": 0,
            "other_flip_0to1_num": 0, "other_flip_0to1_den": 0,
            "clean_ok_remain": 0, "clean_ok_tot": 0,
        }
        gen = torch.Generator(device=DEVICE).manual_seed(seed_rng + 1000 + param)

        for st in range(0, N, bs):
            en = min(st + bs, N)
            xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
            yb = sub.targets[st:en].to(DEVICE, dtype=torch.long)
            cp = clean_preds[st:en].to(DEVICE)
            cok = clean_ok[st:en].to(DEVICE)
            B = xb.shape[0]
            is_w = (xb == 0)
            is_w3 = is_w.unsqueeze(-1)
            valid = yb != -100

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e0 = model.token_embeddings(xb)
                # Collect needed clean wall checkpoints for this batch
                need_clean = mode in (
                    "rewind_L12_from_L4",
                    "fastfwd_L4_from_L12",
                    "xswap_shared_L4",
                    "xswap_shared_L8",
                )
                c_saved: dict[int, torch.Tensor] = {}
                if need_clean:
                    xc = e0
                    for li, blk in enumerate(seq, start=1):
                        xc = blk(xc, return_attn=False, attn_mask=None)
                        if li in (4, 8, 12):
                            c_saved[li] = xc.clone()

                x = e0
                frozen_w = e0 if (mode == "freeze" and param == 0) else None
                for li, blk in enumerate(seq, start=1):
                    # Pre-layer interventions
                    if mode == "rewind_L12_from_L4" and li == 13:
                        x = torch.where(is_w3, c_saved[4], x)
                    elif mode == "fastfwd_L4_from_L12" and li == 5:
                        x = torch.where(is_w3, c_saved[12], x)
                    elif mode in ("xswap_shared_L4", "xswap_shared_L8"):
                        target_li = 5 if mode == "xswap_shared_L4" else 9
                        src_l = 4 if mode == "xswap_shared_L4" else 8
                        if li == target_li:
                            donor_w = torch.roll(is_w, shifts=1, dims=0)
                            donor_x = torch.roll(c_saved[src_l], shifts=1, dims=0)
                            shared = is_w & donor_w  # EXACT same-coordinate shared wall cells!
                            x = torch.where(shared.unsqueeze(-1), donor_x, x)
                            shared_swap_num += int(shared.sum().item())
                            shared_swap_den += int(is_w.sum().item())
                    elif mode in ("mean_ablate_L4", "mean_ablate_L8"):
                        target_li = 5 if mode == "mean_ablate_L4" else 9
                        if li == target_li:
                            wm = (wall_mean_l4 if target_li == 5 else wall_mean_l8).to(x.dtype).unsqueeze(0)
                            x = torch.where(is_w3, wm.expand(B, -1, -1), x)
                    elif mode in (
                        "delta_off_plus",
                        "delta_off_rand",
                        "delta_on_minus",
                        "delta_on_rand",
                        "delta_comp_plus",
                        "delta_comp_rand",
                        "ablate_won",
                        "ablate_woff",
                    ):
                        # param is injection layer L_k (4 or 8), apply right before layer param+1
                        if li == param + 1:
                            w_on_b = local_masks["w_on"][st:en].to(DEVICE)
                            w_off_b = local_masks["w_off"][st:en].to(DEVICE)
                            w_comp_b = local_masks["w_off_comp"][st:en].to(DEVICE)
                            xf = x.float()

                            if mode in ("ablate_won", "ablate_woff"):
                                # Unbiased count-matched random subset of w_on vs w_off
                                n_match = torch.minimum(w_on_b.sum(dim=1), w_off_b.sum(dim=1))
                                sel = torch.zeros_like(w_on_b)
                                src_m = w_on_b if mode == "ablate_won" else w_off_b
                                for bi in range(B):
                                    k = int(n_match[bi].item())
                                    if k > 0:
                                        idxs = torch.where(src_m[bi])[0]
                                        perm = torch.randperm(len(idxs), generator=gen, device=DEVICE)[:k]
                                        sel[bi, idxs[perm]] = True
                                wm = (wall_mean_l4 if param == 4 else wall_mean_l8).unsqueeze(0).expand(B, -1, -1)
                                xf = torch.where(sel.unsqueeze(-1), wm, xf)
                            else:
                                # Per-maze mean of w_on and w_off; use alpha=2.0 for clear signal vs norm-matched ortho random
                                alpha = 2.0
                                on_cnt = w_on_b.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                                off_cnt = w_off_b.float().sum(dim=1, keepdim=True).clamp_min(1.0)
                                mu_on = (xf * w_on_b.unsqueeze(-1)).sum(dim=1) / on_cnt      # (B, D)
                                mu_off = (xf * w_off_b.unsqueeze(-1)).sum(dim=1) / off_cnt   # (B, D)
                                delta = mu_on - mu_off                                       # (B, D)
                                has_both = (w_on_b.sum(dim=1) >= 2) & (w_off_b.sum(dim=1) >= 2)
                                delta = delta * has_both.float().unsqueeze(-1)

                                if mode.endswith("_rand"):
                                    r = torch.randn((B, D), generator=gen, device=DEVICE, dtype=torch.float32)
                                    d_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                                    d_unit = delta / d_norm
                                    r_orth = r - (r * d_unit).sum(dim=-1, keepdim=True) * d_unit
                                    r_orth = F.normalize(r_orth, dim=-1) * d_norm
                                    vec = (alpha * r_orth).unsqueeze(1)
                                else:
                                    vec = (alpha * delta).unsqueeze(1)

                                if mode in ("delta_off_plus", "delta_off_rand"):
                                    xf = torch.where(w_off_b.unsqueeze(-1), xf + vec, xf)
                                elif mode in ("delta_on_minus", "delta_on_rand"):
                                    sign = -1.0 if mode == "delta_on_minus" else 1.0
                                    xf = torch.where(w_on_b.unsqueeze(-1), xf + sign * vec, xf)
                                elif mode in ("delta_comp_plus", "delta_comp_rand"):
                                    xf = torch.where(w_comp_b.unsqueeze(-1), xf + vec, xf)
                            x = xf.to(x.dtype)

                    # Run layer
                    x = blk(x, return_attn=False, attn_mask=None)

                    # Post-layer wall freeze (full wall or count-matched local on/off wall)
                    if mode == "freeze":
                        if li == param and param > 0:
                            frozen_w = x.clone()
                        elif li > param and frozen_w is not None:
                            x = torch.where(is_w3, frozen_w, x)
                    elif mode in ("freeze_won", "freeze_woff"):
                        if li == param:
                            frozen_w = x.clone()
                            w_on_b = local_masks["w_on"][st:en].to(DEVICE)
                            w_off_b = local_masks["w_off"][st:en].to(DEVICE)
                            n_match = torch.minimum(w_on_b.sum(dim=1), w_off_b.sum(dim=1))
                            sel_frz = torch.zeros_like(w_on_b)
                            src_m = w_on_b if mode == "freeze_won" else w_off_b
                            for bi in range(B):
                                k = int(n_match[bi].item())
                                if k > 0:
                                    idxs = torch.where(src_m[bi])[0]
                                    perm = torch.randperm(len(idxs), generator=gen, device=DEVICE)[:k]
                                    sel_frz[bi, idxs[perm]] = True
                            sel_frz3 = sel_frz.unsqueeze(-1)
                        elif li > param and frozen_w is not None:
                            x = torch.where(sel_frz3, frozen_w, x)

                    if lens_f1 is not None and li in lens_f1:
                        pr_l = model.readout(x).argmax(dim=-1)
                        p1, y1 = (pr_l == 1) & valid, (yb == 1) & valid
                        lens_f1[li][0] += float((p1 & y1).sum().item())
                        lens_f1[li][1] += float((p1 & (~y1)).sum().item())
                        lens_f1[li][2] += float(((~p1) & y1).sum().item())

                preds = model.readout(x).argmax(dim=-1)

            ok_b = ((preds == yb) | (~valid)).all(dim=-1)
            ok_cnt += int(ok_b.sum().item())
            flip_num += int(((preds != cp) & valid).sum().item())
            flip_den += int(valid.sum().item())

            if mode.startswith(("delta_", "ablate_w", "freeze_w")):
                # Evaluate flips specifically on cleanly solved mazes for sharpest causal signal!
                ok_m = cok.unsqueeze(-1)  # (B, 1)
                c_off_adj = local_masks["c_off_adj_woff"][st:en].to(DEVICE) & ok_m
                c_on = (yb == 1) & ok_m
                c_comp = local_masks["c_off_comp"][st:en].to(DEVICE) & ok_m
                c_other = local_masks["c_off_other"][st:en].to(DEVICE) & ok_m

                loc["off_adj_flip_0to1_num"] += int(((preds == 1) & (cp == 0) & c_off_adj).sum().item())
                loc["off_adj_flip_0to1_den"] += int(((cp == 0) & c_off_adj).sum().item())
                loc["on_flip_1to0_num"] += int(((preds == 0) & (cp == 1) & c_on).sum().item())
                loc["on_flip_1to0_den"] += int(((cp == 1) & c_on).sum().item())
                loc["comp_flip_0to1_num"] += int(((preds == 1) & (cp == 0) & c_comp).sum().item())
                loc["comp_flip_0to1_den"] += int(((cp == 0) & c_comp).sum().item())
                loc["other_flip_0to1_num"] += int(((preds == 1) & (cp == 0) & c_other).sum().item())
                loc["other_flip_0to1_den"] += int(((cp == 0) & c_other).sum().item())
                loc["clean_ok_remain"] += int((ok_b & cok).sum().item())
                loc["clean_ok_tot"] += int(cok.sum().item())

        ex = round(ok_cnt / N * 100.0, 2)
        out: dict[str, Any] = {
            "exact": ex,
            "delta_exact": round(ex - clean_exact, 2),
            "flip_pct": round(flip_num / max(1, flip_den) * 100.0, 3),
        }
        if shared_swap_den > 0:
            out["shared_wall_frac_pct"] = round(shared_swap_num / shared_swap_den * 100.0, 2)
        if lens_f1 is not None:
            out["lens_f1"] = {
                f"L{l}": round(2.0 * v[0] / max(1.0, 2.0 * v[0] + v[1] + v[2]) * 100.0, 2)
                for l, v in lens_f1.items()
            }
        if mode.startswith(("delta_", "ablate_w", "freeze_w")):
            out["off_adj_flip_0to1_pct"] = round(loc["off_adj_flip_0to1_num"] / max(1, loc["off_adj_flip_0to1_den"]) * 100.0, 3)
            out["on_flip_1to0_pct"] = round(loc["on_flip_1to0_num"] / max(1, loc["on_flip_1to0_den"]) * 100.0, 3)
            out["comp_flip_0to1_pct"] = round(loc["comp_flip_0to1_num"] / max(1, loc["comp_flip_0to1_den"]) * 100.0, 3)
            out["other_flip_0to1_pct"] = round(loc["other_flip_0to1_num"] / max(1, loc["other_flip_0to1_den"]) * 100.0, 3)
            out["clean_ok_break_pct"] = round((1.0 - loc["clean_ok_remain"] / max(1, loc["clean_ok_tot"])) * 100.0, 2)
        return out

    freeze_curve = {f"L{k}": run_wall_interv("freeze", param=k) for k in (0, 2, 4, 6, 8, 10, 12, 14)}
    timewarp = {
        "rewind_L12_from_L4": run_wall_interv("rewind_L12_from_L4"),
        "fastfwd_L4_from_L12": run_wall_interv("fastfwd_L4_from_L12"),
        "xswap_shared_L4": run_wall_interv("xswap_shared_L4"),
        "xswap_shared_L8": run_wall_interv("xswap_shared_L8"),
        "mean_ablate_L4": run_wall_interv("mean_ablate_L4"),
        "mean_ablate_L8": run_wall_interv("mean_ablate_L8"),
    }
    local_steer = {}
    for lk in (4, 8):
        local_steer[f"L{lk}"] = {
            "ablate_won": run_wall_interv("ablate_won", param=lk),
            "ablate_woff": run_wall_interv("ablate_woff", param=lk),
            "freeze_won": run_wall_interv("freeze_won", param=lk),
            "freeze_woff": run_wall_interv("freeze_woff", param=lk),
            "off_plus_delta": run_wall_interv("delta_off_plus", param=lk),
            "off_plus_rand": run_wall_interv("delta_off_rand", param=lk),
            "on_minus_delta": run_wall_interv("delta_on_minus", param=lk),
            "on_minus_rand": run_wall_interv("delta_on_rand", param=lk),
            "comp_plus_delta": run_wall_interv("delta_comp_plus", param=lk),
            "comp_plus_rand": run_wall_interv("delta_comp_rand", param=lk),
        }

    return {
        "clean_exact": clean_exact,
        "clean_lens_f1": clean_lens_out,
        "freeze_curve": freeze_curve,
        "timewarp_and_swap": timewarp,
        "local_steering": local_steer,
    }


# ==============================================================================
# PROOF (3): Depth Extrapolation, Convergence, Tree vs Cycle, Topological Errors
# ==============================================================================
@torch.no_grad()
def eval_split_preds(model: nn.Module, sp: MazeSplit, K_eff: int | None = None, bs: int = 256) -> tuple[float, torch.Tensor, torch.Tensor]:
    N, S = sp.tokens.shape
    preds_all = torch.empty((N, S), dtype=torch.int8)
    ok_all = torch.empty((N,), dtype=torch.bool)
    K_arg = None
    if K_eff is not None:
        assert isinstance(model, LoopedMazeTransformer)
        assert K_eff % model.n_recurrent_layers == 0
        K_arg = K_eff // model.n_recurrent_layers
    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sp.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sp.targets[st:en].to(DEVICE, dtype=torch.long)
        valid = yb != -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb, K=K_arg) if K_arg is not None else model(xb)
        pr = logits.argmax(dim=-1)
        preds_all[st:en] = pr.to(torch.int8).cpu()
        ok_all[st:en] = ((pr == yb) | (~valid)).all(dim=-1).cpu()
    return round(float(ok_all.float().mean().item() * 100.0), 2), preds_all, ok_all


@torch.no_grad()
def eval_depth_extrap_and_drift(model: LoopedMazeTransformer, sp: MazeSplit, n_samples: int, k_effs: list[int]) -> dict[str, Any]:
    sub = sp.slice(n_samples)
    N, S = sub.tokens.shape
    max_k_eff = max(k_effs)
    max_K = max_k_eff // model.n_recurrent_layers
    assert max_k_eff % model.n_recurrent_layers == 0
    k_set = set(k_effs)
    drift_targets = {16, 20, 24, 32, 48} & k_set

    ok_counts = {k: 0 for k in k_effs}
    tp = {k: 0.0 for k in k_effs}
    fp = {k: 0.0 for k in k_effs}
    fn = {k: 0.0 for k in k_effs}
    # Fixed-point drift & L2 norm for BOTH Corridor and Wall across K_eff
    corr_drift_from16 = {k: 0.0 for k in k_effs if k > 16}
    wall_drift_from16 = {k: 0.0 for k in k_effs if k > 16}
    corr_drift_step4 = {k: 0.0 for k in k_effs if k >= 20}
    wall_drift_step4 = {k: 0.0 for k in k_effs if k >= 20}
    corr_norm = {k: 0.0 for k in k_effs}
    wall_norm = {k: 0.0 for k in k_effs}
    n_c_tot = 0
    n_w_tot = 0

    static_wall = model.attn_mask_mode == "static_wall"
    bs = 128
    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sub.targets[st:en].to(DEVICE, dtype=torch.long)
        is_w2 = (xb == 0)
        is_w = is_w2.unsqueeze(-1)
        is_c = ~is_w2
        valid = yb != -100
        n_c_tot += int(is_c.sum().item())
        n_w_tot += int(is_w2.sum().item())

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e0 = model.token_embeddings(xb)
            x = e0
            h16 = None
            h_prev4: dict[int, torch.Tensor] = {}
            v_layer = 0
            for _ in range(max_K):
                for blk in model.layers:
                    v_layer += 1
                    x = blk(x, return_attn=False, attn_mask=None)
                    if static_wall:
                        x = torch.where(is_w, e0, x)
                    if v_layer in (16, 20, 28, 44):
                        h_prev4[v_layer] = x.float()
                    if v_layer == 16:
                        h16 = x.float()
                    if v_layer in k_set:
                        pr = model.readout(x).argmax(dim=-1)
                        ok_counts[v_layer] += int(((pr == yb) | (~valid)).all(dim=-1).sum().item())
                        p1, y1 = (pr == 1) & valid, (yb == 1) & valid
                        tp[v_layer] += float((p1 & y1).sum().item())
                        fp[v_layer] += float((p1 & (~y1)).sum().item())
                        fn[v_layer] += float(((~p1) & y1).sum().item())
                        xf = x.float()
                        xn = xf.norm(dim=-1)
                        corr_norm[v_layer] += float(xn[is_c].sum().item())
                        wall_norm[v_layer] += float(xn[is_w2].sum().item())
                        if v_layer > 16 and h16 is not None:
                            d16 = (xf - h16).norm(dim=-1) / (h16.norm(dim=-1) + 1e-6)
                            corr_drift_from16[v_layer] += float(d16[is_c].sum().item())
                            wall_drift_from16[v_layer] += float(d16[is_w2].sum().item())
                            if (v_layer - 4) in h_prev4:
                                hp = h_prev4[v_layer - 4]
                                d4 = (xf - hp).norm(dim=-1) / (hp.norm(dim=-1) + 1e-6)
                                corr_drift_step4[v_layer] += float(d4[is_c].sum().item())
                                wall_drift_step4[v_layer] += float(d4[is_w2].sum().item())

    out: dict[str, Any] = {
        "exact": {}, "f1": {},
        "corr_norm": {}, "wall_norm": {},
        "corr_drift_from_16": {}, "wall_drift_from_16": {},
        "corr_drift_step4": {}, "wall_drift_step4": {},
    }
    for k in k_effs:
        out["exact"][f"K{k}"] = round(ok_counts[k] / N * 100.0, 2)
        out["f1"][f"K{k}"] = round(2.0 * tp[k] / max(1.0, 2.0 * tp[k] + fp[k] + fn[k]) * 100.0, 2)
        out["corr_norm"][f"K{k}"] = round(corr_norm[k] / max(1, n_c_tot), 2)
        out["wall_norm"][f"K{k}"] = round(wall_norm[k] / max(1, n_w_tot), 2)
        if k > 16:
            out["corr_drift_from_16"][f"K{k}"] = round(corr_drift_from16[k] / max(1, n_c_tot), 4)
            out["wall_drift_from_16"][f"K{k}"] = round(wall_drift_from16[k] / max(1, n_w_tot), 4)
        if k in corr_drift_step4 and (k - 4) in (16, 20, 28, 44):
            out["corr_drift_step4"][f"K{k}"] = round(corr_drift_step4[k] / max(1, n_c_tot), 4)
            out["wall_drift_step4"][f"K{k}"] = round(wall_drift_step4[k] / max(1, n_w_tot), 4)
    return out


@torch.no_grad()
def eval_logit_lens_curve(model: nn.Module, sp: MazeSplit, n_samples: int) -> dict[str, Any]:
    sub = sp.slice(n_samples)
    N = len(sub)
    layers_eval = (2, 4, 6, 8, 10, 12, 14, 16)
    ok_c = {l: 0 for l in layers_eval}
    tp = {l: 0.0 for l in layers_eval}
    fp = {l: 0.0 for l in layers_eval}
    fn = {l: 0.0 for l in layers_eval}

    for st in range(0, N, 128):
        en = min(st + 128, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sub.targets[st:en].to(DEVICE, dtype=torch.long)
        valid = yb != -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            states = model(xb, return_states=True)["states"]
            for l in layers_eval:
                pr = model.readout(states[l - 1]).argmax(dim=-1)
                ok_c[l] += int(((pr == yb) | (~valid)).all(dim=-1).sum().item())
                p1, y1 = (pr == 1) & valid, (yb == 1) & valid
                tp[l] += float((p1 & y1).sum().item())
                fp[l] += float((p1 & (~y1)).sum().item())
                fn[l] += float(((~p1) & y1).sum().item())

    return {
        "exact": {f"L{l}": round(ok_c[l] / N * 100.0, 2) for l in layers_eval},
        "f1": {f"L{l}": round(2.0 * tp[l] / max(1.0, 2.0 * tp[l] + fp[l] + fn[l]) * 100.0, 2) for l in layers_eval},
    }


def classify_maze_error(tok_1d: np.ndarray, tgt_1d: np.ndarray, pred_1d: np.ndarray, g: int) -> str:
    """Mutually exclusive & exhaustive topological error taxonomy for a single failed maze.

    Returns one of:
      - 'path_break_pure_fn'  : S-G disconnected in pred==1, FP == 0 (pure under-propagation)
      - 'path_break_mixed'    : S-G disconnected in pred==1, FP > 0 (broken + misplaced cells)
      - 'wrong_cycle_branch'  : S-G connected in pred==1, FN > 0 (took an alternative cycle detour)
      - 'both_branches_cycle' : Full shortest path lit (FN == 0), pred==1 graph contains a cycle
      - 'dead_end_residue'    : Full shortest path lit (FN == 0), pred==1 graph is acyclic (dead-end spurs)
    """
    tok = tok_1d.reshape(g, g)
    tgt = tgt_1d.reshape(g, g)
    valid = tok != 0
    pred = (pred_1d.reshape(g, g) == 1) & valid
    y1 = (tgt == 1) & valid

    s_pos = np.argwhere(tok == 2)
    g_pos = np.argwhere(tok == 3)
    sr, sc = int(s_pos[0, 0]), int(s_pos[0, 1])
    gr, gc = int(g_pos[0, 0]), int(g_pos[0, 1])

    fn = int((y1 & (~pred)).sum())
    fp = int((pred & (~y1)).sum())

    # BFS from S over pred==1 cells to check S-G connectivity
    connected = False
    if pred[sr, sc] and pred[gr, gc]:
        vis = np.zeros((g, g), dtype=bool)
        q = deque([(sr, sc)])
        vis[sr, sc] = True
        while q:
            r, c = q.popleft()
            if r == gr and c == gc:
                connected = True
                break
            if r > 0 and pred[r - 1, c] and not vis[r - 1, c]:
                vis[r - 1, c] = True; q.append((r - 1, c))
            if r + 1 < g and pred[r + 1, c] and not vis[r + 1, c]:
                vis[r + 1, c] = True; q.append((r + 1, c))
            if c > 0 and pred[r, c - 1] and not vis[r, c - 1]:
                vis[r, c - 1] = True; q.append((r, c - 1))
            if c + 1 < g and pred[r, c + 1] and not vis[r, c + 1]:
                vis[r, c + 1] = True; q.append((r, c + 1))

    if not connected:
        return "path_break_pure_fn" if fp == 0 else "path_break_mixed"
    if fn > 0:
        return "wrong_cycle_branch"

    # FN == 0 and FP > 0: check if induced 4-neighbor graph on pred==1 has any cycle (E > V - C)
    V = int(pred.sum())
    E = int((pred[:-1, :] & pred[1:, :]).sum() + (pred[:, :-1] & pred[:, 1:]).sum())
    # Count connected components of pred
    vis2 = np.zeros((g, g), dtype=bool)
    C = 0
    for r in range(g):
        for c in range(g):
            if pred[r, c] and not vis2[r, c]:
                C += 1
                q = deque([(r, c)])
                vis2[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    if cr > 0 and pred[cr - 1, cc] and not vis2[cr - 1, cc]:
                        vis2[cr - 1, cc] = True; q.append((cr - 1, cc))
                    if cr + 1 < g and pred[cr + 1, cc] and not vis2[cr + 1, cc]:
                        vis2[cr + 1, cc] = True; q.append((cr + 1, cc))
                    if cc > 0 and pred[cr, cc - 1] and not vis2[cr, cc - 1]:
                        vis2[cr, cc - 1] = True; q.append((cr, cc - 1))
                    if cc + 1 < g and pred[cr, cc + 1] and not vis2[cr, cc + 1]:
                        vis2[cr, cc + 1] = True; q.append((cr, cc + 1))

    if E > V - C:
        return "both_branches_cycle"
    return "dead_end_residue"


def summarize_error_taxonomy(
    sp: MazeSplit,
    preds_sw: torch.Tensor,
    ok_sw: torch.Tensor,
    preds_gl: torch.Tensor,
    ok_gl: torch.Tensor,
) -> dict[str, Any]:
    tok_np = sp.tokens.numpy()
    tgt_np = sp.targets.numpy()
    psw_np = preds_sw.numpy()
    pgl_np = preds_gl.numpy()
    osw_np = ok_sw.numpy()
    ogl_np = ok_gl.numpy()
    N = len(sp)
    g = sp.grid_size

    cats = ["path_break_pure_fn", "path_break_mixed", "wrong_cycle_branch", "both_branches_cycle", "dead_end_residue"]

    def bucket_stats(idxs: np.ndarray, preds_arr: np.ndarray) -> dict[str, Any]:
        cnt = {c: 0 for c in cats}
        for i in idxs:
            cnt[classify_maze_error(tok_np[i], tgt_np[i], preds_arr[i], g)] += 1
        tot = len(idxs)
        pct_of_subset = {c: round(cnt[c] / max(1, tot) * 100.0, 2) for c in cats}
        pct_of_all = {c: round(cnt[c] / N * 100.0, 2) for c in cats}
        # Also aggregated path_break = pure_fn + mixed
        pct_of_subset["path_break_total"] = round((cnt["path_break_pure_fn"] + cnt["path_break_mixed"]) / max(1, tot) * 100.0, 2)
        pct_of_all["path_break_total"] = round((cnt["path_break_pure_fn"] + cnt["path_break_mixed"]) / N * 100.0, 2)
        return {"count": int(tot), "rate_of_dataset_pct": round(tot / N * 100.0, 2), "counts": cnt, "pct_of_subset": pct_of_subset, "pct_of_all": pct_of_all}

    sw_fail = np.where(~osw_np)[0]
    gl_fail = np.where(~ogl_np)[0]
    rescued = np.where((~osw_np) & ogl_np)[0]
    regressed = np.where(osw_np & (~ogl_np))[0]

    return {
        "n_total": int(N),
        "sw_exact": round(float(osw_np.mean() * 100.0), 2),
        "gl_exact": round(float(ogl_np.mean() * 100.0), 2),
        "rescued_pct_of_all": round(len(rescued) / N * 100.0, 2),
        "regressed_pct_of_all": round(len(regressed) / N * 100.0, 2),
        "sw_all_failures": bucket_stats(sw_fail, psw_np),
        "gl_all_failures": bucket_stats(gl_fail, pgl_np),
        "rescued_sw_fail_gl_pass": bucket_stats(rescued, psw_np),
        "regressed_sw_pass_gl_fail": bucket_stats(regressed, pgl_np),
    }


# ==============================================================================
# WORKERS: smoke, seed, merge
# ==============================================================================
def run_smoke() -> None:
    t0 = time.time()
    print("=== SMOKE TEST (ouro-2x8_d128 & deep-16_d128, s42, tiny subsets) ===", flush=True)
    splits, _ = load_maze_dataset(DATA_PATH)
    m_gl = load_ckpt(ckpt_path_for("ouro-2x8_d128", "global", 42))
    m_sw = load_ckpt(ckpt_path_for("ouro-2x8_d128", "static_wall", 42))

    # Proof 1
    p1_gl = eval_proof1_one(m_gl, splits["test_id"], n_samples=64, compute_attn_flow=True)
    p1_sw = eval_proof1_one(m_sw, splits["test_id"], n_samples=64, compute_attn_flow=False)
    print(f"[P1] ouro-2x8 GL L16 E_out1: corr={p1_gl['E_out1_corr_pct'][-1]}% wall={p1_gl['E_out1_wall_pct'][-1]}% | "
          f"L16 eRank_cen: corr={p1_gl['erank']['L16']['corr_erank_cen']} wall={p1_gl['erank']['L16']['wall_erank_cen']} | "
          f"cos(L4,L12): corr={p1_gl['conveyor']['cos_L4_L12_corr']} wall={p1_gl['conveyor']['cos_L4_L12_wall']} | "
          f"offload MaxMed SW={p1_sw['offloading']['corr_max_med_mean']}->GL={p1_gl['offloading']['corr_max_med_mean']}", flush=True)

    # Proof 2
    masks_58 = build_local_wall_masks(splits["test_ood_d58"].tokens[:64], splits["test_ood_d58"].targets[:64], 15)
    print(f"[P2 masks] avg w_on={masks_58['w_on'].float().sum(1).mean():.1f}, w_off={masks_58['w_off'].float().sum(1).mean():.1f}, "
          f"valid_comp={(masks_58['w_off_comp'].sum(1) > 0).sum().item()}/64", flush=True)
    p2 = eval_proof2_one(m_gl, splits["test_ood_d58"], n_samples=64, local_masks=masks_58, seed_rng=42)
    print(f"[P2] clean={p2['clean_exact']}% | frzL0={p2['freeze_curve']['L0']['exact']}% frzL4={p2['freeze_curve']['L4']['exact']}% "
          f"frzL8={p2['freeze_curve']['L8']['exact']}% frzL12={p2['freeze_curve']['L12']['exact']}% | "
          f"rewind={p2['timewarp_and_swap']['rewind_L12_from_L4']['delta_exact']:+.1f} "
          f"xswapL4={p2['timewarp_and_swap']['xswap_shared_L4']['delta_exact']:+.1f} (sh={p2['timewarp_and_swap']['xswap_shared_L4']['shared_wall_frac_pct']}%) | "
          f"L8 off+D 0->1={p2['local_steering']['L8']['off_plus_delta']['off_adj_flip_0to1_pct']}% vs rand={p2['local_steering']['L8']['off_plus_rand']['off_adj_flip_0to1_pct']}% | "
          f"L8 comp={p2['local_steering']['L8']['comp_plus_delta']['comp_flip_0to1_pct']}% vs other={p2['local_steering']['L8']['comp_plus_delta']['other_flip_0to1_pct']}%", flush=True)

    # Proof 3
    dep_gl = eval_depth_extrap_and_drift(m_gl, splits["test_ood_d58"], n_samples=128, k_effs=[16, 20, 24, 32, 48])
    dep_sw = eval_depth_extrap_and_drift(m_sw, splits["test_ood_d58"], n_samples=128, k_effs=[16, 20, 24, 32, 48])
    print(f"[P3 extrap] GL={dep_gl['exact']} | SW={dep_sw['exact']}", flush=True)
    ex_sw, p_sw, ok_sw = eval_split_preds(m_sw, splits["test_ood_d58"].slice(256))
    ex_gl, p_gl, ok_gl = eval_split_preds(m_gl, splits["test_ood_d58"].slice(256))
    tax = summarize_error_taxonomy(splits["test_ood_d58"].slice(256), p_sw, ok_sw, p_gl, ok_gl)
    print(f"[P3 tax] SW={ex_sw}% GL={ex_gl}% rescued={tax['rescued_pct_of_all']}% buckets={tax['rescued_sw_fail_gl_pass']['pct_of_subset']}", flush=True)
    print(f"SMOKE TEST PASSED in {time.time()-t0:.1f}s!", flush=True)


def run_seed(seed: int) -> None:
    t0 = time.time()
    PART_DIR.mkdir(parents=True, exist_ok=True)
    splits, _ = load_maze_dataset(DATA_PATH)

    n_p1 = 256
    n_p2 = 512
    n_p3_extrap = 1024
    n_p3_extrap19 = 512
    n_p3_lens = 1024
    k_effs = [16, 20, 24, 32, 48]

    print(f"[s{seed}] Precomputing local counterfactual masks for ood_d58[:{n_p2}] & ood_d50[:{n_p2}]...", flush=True)
    masks_d58 = build_local_wall_masks(splits["test_ood_d58"].tokens[:n_p2], splits["test_ood_d58"].targets[:n_p2], 15)
    masks_d50 = build_local_wall_masks(splits["test_ood_d50"].tokens[:n_p2], splits["test_ood_d50"].targets[:n_p2], 15)

    out: dict[str, Any] = {
        "seed": seed,
        "proof1_global_id": {},
        "proof1_global_d58": {},
        "proof1_sw_id": {},
        "proof1_sw_d58": {},
        "proof2_d58": {},
        "proof2_d50": {},
        "proof3": {},
    }

    # --- Loop over all 8 global models (Proof 1 & Proof 2) ---
    for name in GLOBAL_MODELS:
        tm = time.time()
        m = load_ckpt(ckpt_path_for(name, "global", seed))
        out["proof1_global_id"][name] = eval_proof1_one(m, splits["test_id"], n_p1, compute_attn_flow=True)
        out["proof1_global_d58"][name] = eval_proof1_one(m, splits["test_ood_d58"], n_p1, compute_attn_flow=False)
        out["proof2_d58"][name] = eval_proof2_one(m, splits["test_ood_d58"], n_p2, masks_d58, seed_rng=seed)
        out["proof2_d50"][name] = eval_proof2_one(m, splits["test_ood_d50"], n_p2, masks_d50, seed_rng=seed + 100)
        p1 = out["proof1_global_id"][name]
        p2 = out["proof2_d58"][name]
        print(
            f"[s{seed} GL] {name:14s} ({time.time()-tm:4.1f}s) | "
            f"P1 L16 E_out C={p1['E_out1_corr_pct'][-1]:4.1f}% W={p1['E_out1_wall_pct'][-1]:4.1f}% "
            f"eRank C={p1['erank']['L16']['corr_erank_cen']:5.1f} W={p1['erank']['L16']['wall_erank_cen']:5.1f} | "
            f"P2 d58 cln={p2['clean_exact']:5.1f}% frz4={p2['freeze_curve']['L4']['exact']:5.1f}% "
            f"rew={p2['timewarp_and_swap']['rewind_L12_from_L4']['delta_exact']:+5.1f} "
            f"xsw4={p2['timewarp_and_swap']['xswap_shared_L4']['delta_exact']:+5.1f} "
            f"L8 off+D={p2['local_steering']['L8']['off_plus_delta']['off_adj_flip_0to1_pct']:.2f}%",
            flush=True,
        )
        del m
        torch.cuda.empty_cache()

    # --- Paired static_wall vs global (Proof 1 Offloading + Proof 3 full suite) ---
    for name in PAIRED_MODELS:
        tm = time.time()
        m_gl = load_ckpt(ckpt_path_for(name, "global", seed))
        m_sw = load_ckpt(ckpt_path_for(name, "static_wall", seed))

        out["proof1_sw_id"][name] = eval_proof1_one(m_sw, splits["test_id"], n_p1, compute_attn_flow=False)
        out["proof1_sw_d58"][name] = eval_proof1_one(m_sw, splits["test_ood_d58"], n_p1, compute_attn_flow=False)

        p3_entry: dict[str, Any] = {
            "lens_d58_gl": eval_logit_lens_curve(m_gl, splits["test_ood_d58"], n_p3_lens),
            "lens_d58_sw": eval_logit_lens_curve(m_sw, splits["test_ood_d58"], n_p3_lens),
            "bench_full": {},
        }

        if name in LOOPED_PAIRED:
            p3_entry["extrap_d58_gl"] = eval_depth_extrap_and_drift(m_gl, splits["test_ood_d58"], n_p3_extrap, k_effs)
            p3_entry["extrap_d58_sw"] = eval_depth_extrap_and_drift(m_sw, splits["test_ood_d58"], n_p3_extrap, k_effs)
            p3_entry["extrap_19x19_gl"] = eval_depth_extrap_and_drift(m_gl, splits["zeroshot_19x19"], n_p3_extrap19, k_effs)
            p3_entry["extrap_19x19_sw"] = eval_depth_extrap_and_drift(m_sw, splits["zeroshot_19x19"], n_p3_extrap19, k_effs)

        # Full n=4,096 Tree vs Braided benchmark + full n=4,096 ood_d58 topological failure taxonomy
        for spn in ("test_tree_id", "test_id", "test_tree_ood_d50", "test_ood_d50", "test_ood_d58"):
            ex_gl, p_gl, ok_gl = eval_split_preds(m_gl, splits[spn])
            ex_sw, p_sw, ok_sw = eval_split_preds(m_sw, splits[spn])
            p3_entry["bench_full"][spn] = {"gl": ex_gl, "sw": ex_sw, "diff": round(ex_gl - ex_sw, 2)}
            if spn == "test_ood_d58":
                p3_entry["taxonomy_d58"] = summarize_error_taxonomy(splits[spn], p_sw, ok_sw, p_gl, ok_gl)
            elif spn == "test_ood_d50":
                p3_entry["taxonomy_d50"] = summarize_error_taxonomy(splits[spn], p_sw, ok_sw, p_gl, ok_gl)

        out["proof3"][name] = p3_entry
        bf = p3_entry["bench_full"]
        tx = p3_entry["taxonomy_d58"]["rescued_sw_fail_gl_pass"]["pct_of_subset"]
        ex_str = ""
        if name in LOOPED_PAIRED:
            eg = p3_entry["extrap_d58_gl"]["exact"]
            es = p3_entry["extrap_d58_sw"]["exact"]
            ex_str = f" | K16->48 GL={eg['K16']}->{eg['K48']} SW={es['K16']}->{es['K48']}"
        print(
            f"[s{seed} P3] {name:14s} ({time.time()-tm:4.1f}s) | "
            f"Tree50 SW={bf['test_tree_ood_d50']['sw']:5.1f} GL={bf['test_tree_ood_d50']['gl']:5.1f} ({bf['test_tree_ood_d50']['diff']:+5.1f}) | "
            f"Cyc50 SW={bf['test_ood_d50']['sw']:5.1f} GL={bf['test_ood_d50']['gl']:5.1f} ({bf['test_ood_d50']['diff']:+5.1f}) | "
            f"d58 resc={p3_entry['taxonomy_d58']['rescued_pct_of_all']:4.1f}% "
            f"(brk={tx['path_break_total']:.0f}%, cycW={tx['wrong_cycle_branch']:.0f}%, cycB={tx['both_branches_cycle']:.0f}%, dead={tx['dead_end_residue']:.0f}%)"
            f"{ex_str}",
            flush=True,
        )
        del m_gl, m_sw
        torch.cuda.empty_cache()

    out_path = PART_DIR / f"proofs_s{seed}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[s{seed}] ALL DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


def agg_recursive(objs: list[Any], dec: int = 2) -> Any:
    """Recursively aggregate a list of matching nested dicts/lists/numbers into mean±std dicts."""
    first = objs[0]
    if isinstance(first, dict):
        return {k: agg_recursive([o[k] for o in objs], dec=dec) for k in first.keys()}
    if isinstance(first, list):
        return [agg_recursive([o[i] for o in objs], dec=dec) for i in range(len(first))]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        arr = np.array(objs, dtype=np.float64)
        # Preserve 4 decimals for small numbers (cosines, drift, step_rel)
        use_dec = 4 if (abs(float(arr.mean())) < 1.5 and any(isinstance(x, float) for x in objs)) else dec
        return {
            "mean": round(float(arr.mean()), use_dec),
            "std": round(float(arr.std(ddof=0)), use_dec),
            "per_seed": [round(float(x), use_dec) for x in objs],
        }
    return first


def run_merge() -> None:
    parts = [json.loads((PART_DIR / f"proofs_s{s}.json").read_text()) for s in SEEDS]
    merged: dict[str, Any] = {"seeds": SEEDS}
    for key in ("proof1_global_id", "proof1_global_d58", "proof1_sw_id", "proof1_sw_d58", "proof2_d58", "proof2_d50", "proof3"):
        merged[key] = agg_recursive([p[key] for p in parts])
    OUT_JSON.write_text(json.dumps(merged, indent=2))
    print(f"MERGED 3-SEED DUAL-STATE SUMMARY -> {OUT_JSON}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["smoke", "seed", "merge"], required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.worker == "smoke":
        run_smoke()
    elif args.worker == "seed":
        run_seed(args.seed)
    elif args.worker == "merge":
        run_merge()


if __name__ == "__main__":
    main()
