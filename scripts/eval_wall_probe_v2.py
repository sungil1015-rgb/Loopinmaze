#!/usr/bin/env python3
"""Wall Linear Probe v2 across all 8 models (100k global, D_eff=16, s42):
  Exp #1 (Darcet et al. Local-vs-Global Double Dissociation on single wall token h_w in R^D):
    - Local 1: Own grid position (r, c) R^2
    - Local 2: 4-neighbor wall/corridor layout (4-bit mean Acc%)
    - Global 1: Start S & Goal G coordinates (r_S, c_S, r_G, c_G) R^2
    - Global 2: Total shortest-path length d(S, G) R^2
    Evaluated at L0, L4, L8, L12, L16 on all wall tokens, plus L8/L16 breakdown for
    high-norm (top 10%) vs low-norm (bottom 50%) walls and corridor tokens.

  Exp #4 (Fair Wall-to-Corridor Probe Rigor):
    - 4-1 Dimension Control: 8-Wall MeanPool (dim D, IDENTICAL probe params to Corridor-Only!)
      vs 8-Wall Concat (dim 8D) vs Corridor-Only (dim D)
    - 4-2 Zero-Shot OOD Transfer: Probe trained ONLY on 15x15 val_id[:384], evaluated frozen on
      test_id[:256], test_ood_d58[:256], and zeroshot_19x19[:256] (Cell F1% & Full-Maze Exact%).

Output:
  - outputs/analysis/wall_probe_v2_8models_summary.json
"""
from __future__ import annotations

import json
import sys
import time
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
OUT_JSON = ROOT / "outputs/analysis/wall_probe_v2_8models_summary.json"

ROSTER = [
    ("ouro-1x16_d128", ROOT / "outputs/maze15_master_100k/ouro-1x16_d128_h4_s42/checkpoint_best_val.pt"),
    ("ouro-2x8_d128",  ROOT / "outputs/maze15_master_100k/ouro-2x8_d128_h4_s42/checkpoint_best_val.pt"),
    ("ouro-4x4_d128",  ROOT / "outputs/maze15_master_100k/ouro-4x4_d128_h4_s42/checkpoint_best_val.pt"),
    ("ouro-1x16_d512", ROOT / "outputs/maze15_master_100k_regctrl/ouro-1x16_d512_h16_s42/checkpoint_best_val.pt"),
    ("ouro-2x8_d384",  ROOT / "outputs/maze15_master_100k_regctrl/ouro-2x8_d384_h12_s42/checkpoint_best_val.pt"),
    ("basis2-16_d128", ROOT / "outputs/maze15_master_100k_regctrl/basis2-16_d128_h4_s42/checkpoint_best_val.pt"),
    ("deep-16_d64",    ROOT / "outputs/maze15_master_100k_regctrl/deep-16_d64_h2_s42/checkpoint_best_val.pt"),
    ("deep-16_d128",   ROOT / "outputs/maze15_master_100k/deep-16_d128_h4_s42/checkpoint_best_val.pt"),
]

NEIGHBORS_8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
NEIGHBORS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def load_ckpt(path: Path) -> tuple[nn.Module, int]:
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = ModelConfig.from_dict(ck["model_config"])
    m = build_model(cfg).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m, sum(p.numel() for p in m.parameters())


def get_layer_sequence(model: nn.Module) -> list[nn.Module]:
    if isinstance(model, LoopedMazeTransformer):
        return [blk for _ in range(model.K_max) for blk in model.layers]
    return list(model.layers)


@torch.no_grad()
def collect_selected_layers(model: nn.Module, split: MazeSplit, n_samples: int, layers: list[int]) -> dict[int, torch.Tensor]:
    """Return {layer_idx: Tensor(N, S, D) on CPU float32} for requested layers in 0..16."""
    sub = split.slice(n_samples)
    N, S = sub.tokens.shape
    D = model.cfg.dim
    seq = get_layer_sequence(model)
    out = {l: torch.empty((N, S, D), dtype=torch.float32) for l in layers}
    want = set(layers)

    bs = 64
    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = model.token_embeddings(xb)
            if 0 in want:
                out[0][st:en] = x.float().cpu()
            for l_idx, blk in enumerate(seq, start=1):
                x = blk(x, return_attn=False, attn_mask=None)
                if l_idx in want:
                    out[l_idx][st:en] = x.float().cpu()
    return out


def build_local_global_targets(split: MazeSplit, n_samples: int) -> dict[str, torch.Tensor]:
    """Build per-cell Local and Global targets for all (N, S) cells."""
    sub = split.slice(n_samples)
    toks = sub.tokens  # (N, S)
    targs = sub.targets  # (N, S)
    N, S = toks.shape
    g = sub.grid_size
    tok2d = toks.view(N, g, g)

    # Local 1: own (r, c) normalized to [0, 1] -> (N, S, 2)
    rr, cc = torch.meshgrid(
        torch.linspace(0.0, 1.0, g), torch.linspace(0.0, 1.0, g), indexing="ij"
    )
    pos_rc = torch.stack([rr, cc], dim=-1).reshape(1, S, 2).expand(N, S, 2).clone()

    # Local 2: 4-neighbor is_corridor (tokens != 0) -> (N, S, 4)
    is_c = (tok2d != 0).float()
    c_pad = F.pad(is_c, (1, 1, 1, 1), mode="constant", value=0.0)
    nb4 = []
    for dr, dc in NEIGHBORS_4:
        nb4.append(c_pad[:, 1 + dr : 1 + dr + g, 1 + dc : 1 + dc + g].reshape(N, S))
    local_nb4 = torch.stack(nb4, dim=-1)  # (N, S, 4)

    # Global 1: S and G normalized coords (r_S, c_S, r_G, c_G) -> broadcast (N, S, 4)
    s_idx = (toks == 2).float().argmax(dim=-1)  # (N,)
    g_idx = (toks == 3).float().argmax(dim=-1)  # (N,)
    sg = torch.stack([
        (s_idx // g).float() / (g - 1),
        (s_idx % g).float() / (g - 1),
        (g_idx // g).float() / (g - 1),
        (g_idx % g).float() / (g - 1),
    ], dim=-1)  # (N, 4)
    sg_coords = sg.unsqueeze(1).expand(N, S, 4).clone()

    # Global 2: Shortest path length (count of targets == 1) -> broadcast (N, S, 1)
    plen = (targs == 1).float().sum(dim=-1, keepdim=True)  # (N, 1)
    path_len = plen.unsqueeze(1).expand(N, S, 1).clone()

    return {
        "pos_rc": pos_rc,
        "local_nb4": local_nb4,
        "sg_coords": sg_coords,
        "path_len": path_len,
    }


def ridge_r2_gpu(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, lam: float = 10.0) -> float:
    """Closed-form GPU Ridge regression with train-only standardization -> returns R^2."""
    Xtr = X_tr.to(DEVICE, dtype=torch.float64)
    Ytr = Y_tr.to(DEVICE, dtype=torch.float64)
    Xte = X_te.to(DEVICE, dtype=torch.float64)
    Yte = Y_te.to(DEVICE, dtype=torch.float64)

    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp_min(1e-5)
    Xtr_n = (Xtr - mu) / sd
    Xte_n = (Xte - mu) / sd

    # Append bias column
    ones_tr = torch.ones((Xtr_n.shape[0], 1), device=DEVICE, dtype=torch.float64)
    ones_te = torch.ones((Xte_n.shape[0], 1), device=DEVICE, dtype=torch.float64)
    Atr = torch.cat([Xtr_n, ones_tr], dim=1)
    Ate = torch.cat([Xte_n, ones_te], dim=1)

    D1 = Atr.shape[1]
    reg_mat = torch.eye(D1, device=DEVICE, dtype=torch.float64) * lam
    reg_mat[-1, -1] = 0.0  # do not penalize bias
    W = torch.linalg.solve(Atr.T @ Atr + reg_mat, Atr.T @ Ytr)

    pred = Ate @ W
    ss_res = (Yte - pred).pow(2).sum(dim=0)
    ss_tot = (Yte - Yte.mean(0, keepdim=True)).pow(2).sum(dim=0).clamp_min(1e-12)
    r2 = (1.0 - ss_res / ss_tot).mean().item()
    return round(float(max(-1.0, r2)), 4)


def ridge_multibit_acc_gpu(X_tr: torch.Tensor, Y_tr: torch.Tensor, X_te: torch.Tensor, Y_te: torch.Tensor, lam: float = 10.0) -> float:
    """Fast linear least-squares multi-label classifier (threshold 0.5) -> mean Accuracy%."""
    Xtr = X_tr.to(DEVICE, dtype=torch.float64)
    Ytr = Y_tr.to(DEVICE, dtype=torch.float64)
    Xte = X_te.to(DEVICE, dtype=torch.float64)
    Yte = Y_te.to(DEVICE, dtype=torch.float64)

    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp_min(1e-5)
    Xtr_n = (Xtr - mu) / sd
    Xte_n = (Xte - mu) / sd

    ones_tr = torch.ones((Xtr_n.shape[0], 1), device=DEVICE, dtype=torch.float64)
    ones_te = torch.ones((Xte_n.shape[0], 1), device=DEVICE, dtype=torch.float64)
    Atr = torch.cat([Xtr_n, ones_tr], dim=1)
    Ate = torch.cat([Xte_n, ones_te], dim=1)

    D1 = Atr.shape[1]
    reg_mat = torch.eye(D1, device=DEVICE, dtype=torch.float64) * lam
    reg_mat[-1, -1] = 0.0
    W = torch.linalg.solve(Atr.T @ Atr + reg_mat, Atr.T @ Ytr)
    pred = (Ate @ W > 0.5).to(torch.float64)
    return round(float((pred == Yte).float().mean().item() * 100.0), 2)


def build_wall8_features(H_layer: torch.Tensor, tokens: torch.Tensor, g: int, mode: str) -> torch.Tensor:
    """Build wall-only neighbor features for each cell:
    - mode='concat': (N, S, 8*D) directional concatenation of 8 wall neighbors
    - mode='meanpool': (N, S, D) mean of wall vectors among 8 neighbors (EXACT same dim D as Corridor-Only!)
    """
    N, S, D = H_layer.shape
    H_grid = H_layer.view(N, g, g, D)
    is_w = (tokens == 0).view(N, g, g, 1).to(H_layer.dtype)
    H_wall_only = H_grid * is_w  # strictly zero on corridors / S / G
    H_pad = F.pad(H_wall_only.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)

    if mode == "concat":
        feats = []
        for dr, dc in NEIGHBORS_8:
            sl = H_pad[:, :, 1 + dr : 1 + dr + g, 1 + dc : 1 + dc + g]
            feats.append(sl.permute(0, 2, 3, 1).reshape(N, S, D))
        return torch.cat(feats, dim=-1)
    elif mode == "meanpool":
        w_pad = F.pad(is_w.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)
        acc = torch.zeros((N, D, g, g), dtype=H_layer.dtype)
        cnt = torch.zeros((N, 1, g, g), dtype=H_layer.dtype)
        for dr, dc in NEIGHBORS_8:
            acc += H_pad[:, :, 1 + dr : 1 + dr + g, 1 + dc : 1 + dc + g]
            cnt += w_pad[:, :, 1 + dr : 1 + dr + g, 1 + dc : 1 + dc + g]
        avg = acc / cnt.clamp_min(1.0)
        return avg.permute(0, 2, 3, 1).reshape(N, S, D)
    raise ValueError(mode)


def fit_logistic_probe_gpu(X_tr: torch.Tensor, y_tr: torch.Tensor, reg: float = 1e-2) -> tuple[nn.Linear, torch.Tensor, torch.Tensor]:
    """Fit L2-regularized logistic probe on train split ONLY -> returns (linear, mu, sd)."""
    Xtr = X_tr.to(DEVICE, dtype=torch.float32)
    ytr = y_tr.to(DEVICE, dtype=torch.float32)
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp_min(1e-5)
    Xtr_n = (Xtr - mu) / sd

    lin = nn.Linear(Xtr.shape[1], 1, device=DEVICE)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = lin(Xtr_n).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(lg, ytr) + reg * lin.weight.pow(2).sum() / Xtr.shape[1]
        loss.backward()
        return loss

    opt.step(closure)
    return lin, mu, sd


@torch.no_grad()
def eval_logistic_probe_gpu(
    lin: nn.Linear,
    mu: torch.Tensor,
    sd: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    te_maze_ids: torch.Tensor,
    n_te_mazes: int,
) -> dict[str, float]:
    Xte_n = (X_te.to(DEVICE, dtype=torch.float32) - mu) / sd
    yte = y_te.to(DEVICE, dtype=torch.float32)
    pred = (lin(Xte_n).squeeze(-1) > 0).float()
    tp = float(((pred == 1) & (yte == 1)).sum().item())
    fp = float(((pred == 1) & (yte == 0)).sum().item())
    fn = float(((pred == 0) & (yte == 1)).sum().item())
    f1 = (2.0 * tp / max(1.0, 2.0 * tp + fp + fn)) * 100.0

    errs = (pred != yte).cpu().numpy()
    mids = te_maze_ids.numpy()
    maze_has_err = np.zeros(n_te_mazes, dtype=bool)
    np.logical_or.at(maze_has_err, mids, errs)
    exact = float((~maze_has_err).mean() * 100.0)
    return {"f1": round(f1, 2), "exact": round(exact, 2)}


def main() -> None:
    t0 = time.time()
    splits, _ = load_maze_dataset(DATA_PATH)
    n_tr, n_te = 384, 256

    tr_sp = splits["val_id"]
    te_id_sp = splits["test_id"]
    te_d58_sp = splits["test_ood_d58"]
    te_19_sp = splits["zeroshot_19x19"]

    # Targets for Exp #1
    tr_lg = build_local_global_targets(tr_sp, n_tr)
    te_lg = build_local_global_targets(te_id_sp, n_te)

    tr_tok = tr_sp.tokens[:n_tr]
    te_id_tok = te_id_sp.tokens[:n_te]
    te_d58_tok = te_d58_sp.tokens[:n_te]
    te_19_tok = te_19_sp.tokens[:n_te]

    tr_w = (tr_tok == 0)
    te_id_w = (te_id_tok == 0)
    tr_c = (tr_tok != 0)
    te_id_c = (te_id_tok != 0)
    te_d58_c = (te_d58_tok != 0)
    te_19_c = (te_19_tok != 0)

    tr_y_corr = (tr_sp.targets[:n_tr] == 1)[tr_c]
    te_id_y = (te_id_sp.targets[:n_te] == 1)[te_id_c]
    te_d58_y = (te_d58_sp.targets[:n_te] == 1)[te_d58_c]
    te_19_y = (te_19_sp.targets[:n_te] == 1)[te_19_c]

    te_id_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 15 * 15)[te_id_c]
    te_d58_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 15 * 15)[te_d58_c]
    te_19_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 19 * 19)[te_19_c]

    exp1_layers = [0, 4, 8, 12, 16]
    exp4_layers = [4, 8, 16]

    out: dict[str, Any] = {
        "train_split": f"val_id[:{n_tr}]",
        "eval_splits": {
            "test_id": f"test_id[:{n_te}]",
            "test_ood_d58": f"test_ood_d58[:{n_te}]",
            "zeroshot_19x19": f"zeroshot_19x19[:{n_te}]",
        },
        "models": {},
    }

    for label, ckpt_path in ROSTER:
        tm = time.time()
        m, n_params = load_ckpt(ckpt_path)

        H_tr = collect_selected_layers(m, tr_sp, n_tr, exp1_layers)
        H_id = collect_selected_layers(m, te_id_sp, n_te, exp1_layers)
        H_d58 = collect_selected_layers(m, te_d58_sp, n_te, exp4_layers)
        H_19 = collect_selected_layers(m, te_19_sp, n_te, exp4_layers)

        # ---- Exp #1: Local vs Global Double Dissociation ----
        exp1: dict[str, Any] = {"wall_by_layer": {}, "corr_L8_L16": {}, "wall_norm_strata_L8_L16": {}}
        for l in exp1_layers:
            Xw_tr = H_tr[l][tr_w]
            Xw_te = H_id[l][te_id_w]
            exp1["wall_by_layer"][f"L{l}"] = {
                "local_pos_r2": ridge_r2_gpu(Xw_tr, tr_lg["pos_rc"][tr_w], Xw_te, te_lg["pos_rc"][te_id_w]),
                "local_nb4_acc": ridge_multibit_acc_gpu(Xw_tr, tr_lg["local_nb4"][tr_w], Xw_te, te_lg["local_nb4"][te_id_w]),
                "global_sg_r2": ridge_r2_gpu(Xw_tr, tr_lg["sg_coords"][tr_w], Xw_te, te_lg["sg_coords"][te_id_w]),
                "global_plen_r2": ridge_r2_gpu(Xw_tr, tr_lg["path_len"][tr_w], Xw_te, te_lg["path_len"][te_id_w]),
            }
            if l in (8, 16):
                # Corridor tokens for direct Wall-vs-Corridor comparison
                Xc_tr = H_tr[l][tr_c]
                Xc_te = H_id[l][te_id_c]
                exp1["corr_L8_L16"][f"L{l}"] = {
                    "local_pos_r2": ridge_r2_gpu(Xc_tr, tr_lg["pos_rc"][tr_c], Xc_te, te_lg["pos_rc"][te_id_c]),
                    "local_nb4_acc": ridge_multibit_acc_gpu(Xc_tr, tr_lg["local_nb4"][tr_c], Xc_te, te_lg["local_nb4"][te_id_c]),
                    "global_sg_r2": ridge_r2_gpu(Xc_tr, tr_lg["sg_coords"][tr_c], Xc_te, te_lg["sg_coords"][te_id_c]),
                    "global_plen_r2": ridge_r2_gpu(Xc_tr, tr_lg["path_len"][tr_c], Xc_te, te_lg["path_len"][te_id_c]),
                }
                # High-norm (top 10%) vs Low-norm (bottom 50%) wall strata on test_id (evaluated with same all-wall probe!)
                wn_te = Xw_te.norm(dim=-1)
                q90 = torch.quantile(wn_te, 0.90)
                q50 = torch.quantile(wn_te, 0.50)
                hi_m = wn_te >= q90
                lo_m = wn_te <= q50
                exp1["wall_norm_strata_L8_L16"][f"L{l}"] = {
                    "top10_local_pos_r2": ridge_r2_gpu(Xw_tr, tr_lg["pos_rc"][tr_w], Xw_te[hi_m], te_lg["pos_rc"][te_id_w][hi_m]),
                    "bot50_local_pos_r2": ridge_r2_gpu(Xw_tr, tr_lg["pos_rc"][tr_w], Xw_te[lo_m], te_lg["pos_rc"][te_id_w][lo_m]),
                    "top10_global_sg_r2": ridge_r2_gpu(Xw_tr, tr_lg["sg_coords"][tr_w], Xw_te[hi_m], te_lg["sg_coords"][te_id_w][hi_m]),
                    "bot50_global_sg_r2": ridge_r2_gpu(Xw_tr, tr_lg["sg_coords"][tr_w], Xw_te[lo_m], te_lg["sg_coords"][te_id_w][lo_m]),
                    "top10_global_plen_r2": ridge_r2_gpu(Xw_tr, tr_lg["path_len"][tr_w], Xw_te[hi_m], te_lg["path_len"][te_id_w][hi_m]),
                    "bot50_global_plen_r2": ridge_r2_gpu(Xw_tr, tr_lg["path_len"][tr_w], Xw_te[lo_m], te_lg["path_len"][te_id_w][lo_m]),
                }

        # ---- Exp #4: Dimension Control (MeanPool D vs Concat 8D vs Corr D) + OOD Transfer (ID -> d58, 19x19) ----
        exp4: dict[str, Any] = {}
        for l in exp4_layers:
            layer_res: dict[str, Any] = {}
            for feat_name in ("corr_D", "wall8_mean_D", "wall8_concat_8D"):
                if feat_name == "corr_D":
                    F_tr = H_tr[l][tr_c]
                    F_id = H_id[l][te_id_c]
                    F_d58 = H_d58[l][te_d58_c]
                    F_19 = H_19[l][te_19_c]
                elif feat_name == "wall8_mean_D":
                    F_tr = build_wall8_features(H_tr[l], tr_tok, 15, "meanpool")[tr_c]
                    F_id = build_wall8_features(H_id[l], te_id_tok, 15, "meanpool")[te_id_c]
                    F_d58 = build_wall8_features(H_d58[l], te_d58_tok, 15, "meanpool")[te_d58_c]
                    F_19 = build_wall8_features(H_19[l], te_19_tok, 19, "meanpool")[te_19_c]
                else:
                    F_tr = build_wall8_features(H_tr[l], tr_tok, 15, "concat")[tr_c]
                    F_id = build_wall8_features(H_id[l], te_id_tok, 15, "concat")[te_id_c]
                    F_d58 = build_wall8_features(H_d58[l], te_d58_tok, 15, "concat")[te_d58_c]
                    F_19 = build_wall8_features(H_19[l], te_19_tok, 19, "concat")[te_19_c]

                lin, mu, sd = fit_logistic_probe_gpu(F_tr, tr_y_corr)
                layer_res[feat_name] = {
                    "test_id": eval_logistic_probe_gpu(lin, mu, sd, F_id, te_id_y, te_id_mids, n_te),
                    "test_ood_d58": eval_logistic_probe_gpu(lin, mu, sd, F_d58, te_d58_y, te_d58_mids, n_te),
                    "zeroshot_19x19": eval_logistic_probe_gpu(lin, mu, sd, F_19, te_19_y, te_19_mids, n_te),
                }
            exp4[f"L{l}"] = layer_res

        out["models"][label] = {
            "params": n_params,
            "dim": m.cfg.dim,
            "exp1_local_vs_global": exp1,
            "exp4_dimctrl_and_ood": exp4,
        }
        e1_l8 = exp1["wall_by_layer"]["L8"]
        e4_m8 = exp4["L8"]["wall8_mean_D"]
        e4_c16 = exp4["L16"]["wall8_concat_8D"]
        print(
            f"[{label:14s}] ({time.time()-tm:.1f}s) "
            f"L8-Wall pos={e1_l8['local_pos_r2']:.3f} nb4={e1_l8['local_nb4_acc']:.1f}% SG={e1_l8['global_sg_r2']:.3f} plen={e1_l8['global_plen_r2']:.3f} | "
            f"L8 MeanPool(D) id/d58/19={e4_m8['test_id']['f1']}/{e4_m8['test_ood_d58']['f1']}/{e4_m8['zeroshot_19x19']['f1']} | "
            f"L16 Concat(8D) 19x19={e4_c16['zeroshot_19x19']['f1']}% (Ex {e4_c16['zeroshot_19x19']['exact']}%)",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"ALL 8 MODELS DONE in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
