#!/usr/bin/env python3
"""Stage 0: Zero-Training Mechanistic Audit of Prompt Wall (#) KV-Cache Working Memory in 1D Causal AR Maze-LM.

Evaluates all 36 obs225 checkpoints (100k / 300k / 1M x 3 seeds x Core-4) with zero RoPE/Key confounds:
  Part A. Decode-time Prompt KV interventions (test_id, n=512):
    - baseline        : untouched KV-cache greedy rollout
    - wall_V_zero     : zero V at prompt WALL(#) positions (K untouched -> exact same softmax weights)
    - wall_V_mean     : replace wall V(p) with position-matched dataset mean E[V(p) | wall at p] (preserves sink, removes maze info)
    - wall_V_xswap    : replace wall V(p) with ANOTHER maze's wall V(p) at the EXACT same coordinate p (K untouched, zero norm/RoPE shift)
    - wall_KV_drop    : physically mask out (-inf) all prompt WALL(#) positions during decode (LoopKV-style background pruning)
    - nl_V_xswap      : control - cross-maze V-only swap on row-end <NL> tokens
    - offobs_KV_drop  : control - physically mask out off-shortest-path OBS corridor tokens during decode
  Part B. Virtual-layer band sensitivity (1M, n=256):
    - wall_KV_drop and wall_V_mean restricted to L1-4, L5-8, L9-12, L13-16
  Part C. Prompt Wall (#) Content Linear Probing & Norm Ratio (100k & 1M, n=512 -> 384 train / 128 test):
    - Causal downstream-adjacent wall average -> predict corridor is_on_shortest_path (L8, L16, SharedWall L1-16->L8/L16)
    - Control L0 baseline (raw wall embedding + local static features)
    - Wall-only full-maze exact reconstruction at L16
    - Global plan relay: mean/bottom-row wall hidden -> predict first action a_1 (vs <SEP>)
    - Header relay: wall hidden -> predict (r_s, c_s, r_g, c_g) R^2
    - Wall/OBS hidden L2 norm ratio at L8 and L16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.data import load_maze_dataset
from loopinmaze.qa_maze_lm import (
    EOS_ID,
    NL_ID,
    PAD_ID,
    QAMazeLM,
    QAMazeLMConfig,
    WALL_ID,
    convert_maze_split_to_qa,
    simulate_qa_rollout,
)


@torch.no_grad()
def forward_cached_masked(
    model: QAMazeLM,
    tokens: torch.Tensor,
    kv_caches: list[tuple[torch.Tensor, torch.Tensor]],
    start_pos: int,
    drop_mask_per_layer: list[torch.Tensor | None],
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """T=1 KV-cached decode step supporting optional per-layer key drop mask (B, K_len_prefix) bool (True=drop)."""
    x = model.tok_emb(tokens)  # (B, 1, D)
    B = x.shape[0]
    new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
    v_idx = 0
    for _ in range(model.K_max):
        for blk in model.layers:
            h_in = blk.attn_norm(x)
            q, k, v = blk.attn.qkv_proj(h_in).chunk(3, dim=-1)
            q = blk.attn.rope.apply(q.view(B, 1, blk.attn.n_heads, blk.attn.head_dim).transpose(1, 2), start_pos)
            k = blk.attn.rope.apply(k.view(B, 1, blk.attn.n_heads, blk.attn.head_dim).transpose(1, 2), start_pos)
            v = v.view(B, 1, blk.attn.n_heads, blk.attn.head_dim).transpose(1, 2)
            k_prev, v_prev = kv_caches[v_idx]
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            new_caches.append((k, v))

            dm = drop_mask_per_layer[v_idx]
            if dm is not None:
                # dm is (B, P) True where prompt positions are dropped; newly decoded positions P..end are kept (False)
                T_k = k.shape[2]
                P = dm.shape[1]
                attn_mask = torch.zeros((B, 1, 1, T_k), device=x.device, dtype=torch.bool)
                attn_mask[:, 0, 0, :P] = ~dm  # True = attend in PyTorch SDPA boolean mask!
                attn_mask[:, 0, 0, P:] = True
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=False)

            out = out.transpose(1, 2).contiguous().view(B, 1, blk.attn.dim)
            x = x + blk.attn.o_proj(out)
            x = x + blk.ffn(blk.ffn_norm(x))
            v_idx += 1
    return model.lm_head(model.norm(x)), new_caches


def build_same_pos_xswap_indices(is_wall_np: np.ndarray, seed: int = 12345) -> np.ndarray:
    """For each sample i and position p where is_wall_np[i, p] is True, pick another sample j != i
    that ALSO has is_wall_np[j, p] == True. Returns (N, P) int64 donor indices (-1 if no other wall exists).
    """
    rng = np.random.default_rng(seed)
    N, P = is_wall_np.shape
    donors = np.full((N, P), -1, dtype=np.int64)
    for p in range(P):
        ws = np.flatnonzero(is_wall_np[:, p])
        if len(ws) >= 2:
            # Deterministic derangement via random permutation + cyclic shift by 1
            perm = rng.permutation(ws)
            shifted = np.roll(perm, 1)
            donors[perm, p] = shifted
    return donors


@torch.no_grad()
def eval_kv_interventions(
    model: QAMazeLM,
    qa_split: dict[str, Any],
    targets_np: np.ndarray,
    device: torch.device,
    n_eval: int = 512,
    run_layer_bands: bool = False,
) -> dict[str, Any]:
    """Run confound-free decode-time KV interventions after prefilling 0..plen-2 (before <SEP>)."""
    plen = qa_split["prompt_len"]  # 249
    P = plen - 1  # 248 (0..247, everything before <SEP>)
    seqs = qa_split["seqs"][:n_eval].to(device, dtype=torch.long)
    grids = qa_split["raw_grids"][:n_eval].numpy()
    plens = qa_split["path_lengths"][:n_eval].numpy()
    max_new = int(plens.max()) + 16
    pr_pre = seqs[:, :P]  # (N, 248)
    sep_tok = seqs[:, P]  # (N,) == <SEP>

    # Masks on 0..P-1
    is_wall = (pr_pre == WALL_ID)  # (N, 248)
    pos_idx = torch.arange(P, device=device).unsqueeze(0)
    is_nl = (pr_pre == NL_ID) & (pos_idx >= 8)  # 15 row-end <NL>
    tgts = targets_np[:n_eval].reshape(n_eval, 15, 15)
    is_off_obs = torch.zeros((n_eval, P), dtype=torch.bool, device=device)
    for i in range(n_eval):
        g2_tok = pr_pre[i].cpu().numpy()
        for r in range(15):
            for c in range(15):
                p = 8 + 16 * r + c
                if tgts[i, r, c] == 0 and 13 <= int(g2_tok[p]) <= 28:
                    is_off_obs[i, p] = True

    donors_np = build_same_pos_xswap_indices(is_wall.cpu().numpy())
    donors_t = torch.from_numpy(donors_np).to(device)  # (N, 248)
    has_donor = donors_t >= 0
    donors_safe = donors_t.clamp(min=0)
    # Coverage stats: what fraction of wall cells got an exact same-coordinate cross-maze donor?
    wall_xswap_cov = float((is_wall & has_donor).float().sum().item() / max(1, is_wall.float().sum().item()) * 100.0)

    # 1. Single prefill pass over 0..247 to get base caches for all N samples (chunked in 256 to save VRAM)
    n_v = 16
    base_K = [torch.empty((n_eval, 4, P, 32), dtype=torch.bfloat16, device=device) for _ in range(n_v)]
    base_V = [torch.empty((n_eval, 4, P, 32), dtype=torch.bfloat16, device=device) for _ in range(n_v)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for st in range(0, n_eval, 256):
            en = min(st + 256, n_eval)
            _, caches_b = model.forward_cached(pr_pre[st:en], kv_caches=None, start_pos=0)
            for l in range(n_v):
                base_K[l][st:en] = caches_b[l][0]
                base_V[l][st:en] = caches_b[l][1]

    # Precompute position-matched mean wall V_l(p) (fallback to global wall mean where wall count < 5)
    wall_V_mean = []
    w_f = is_wall.float()  # (N, P)
    w_cnt_p = w_f.sum(dim=0)  # (P,)
    for l in range(n_v):
        vf = base_V[l].float()  # (N, 4, P, 32)
        # global wall mean: (4, 32)
        g_mean = (vf * w_f[:, None, :, None]).sum(dim=(0, 2)) / w_f.sum().clamp(min=1.0)
        # per-position wall mean: (4, P, 32)
        p_sum = (vf * w_f[:, None, :, None]).sum(dim=0)  # (4, P, 32)
        p_mean = p_sum / w_cnt_p[None, :, None].clamp(min=1.0)
        use_p = (w_cnt_p >= 5)[None, :, None]
        pm = torch.where(use_p, p_mean, g_mean[:, None, :].expand_as(p_mean)).to(torch.bfloat16)
        wall_V_mean.append(pm)  # (4, P, 32)

    def run_condition(mode: str, layers_active: set[int] | None = None, n_sub: int = n_eval) -> dict[str, float]:
        if layers_active is None:
            layers_active = set(range(n_v))
        exact, reach, wall_h, stop_h = 0, 0, 0, 0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, n_sub, 128):
                en = min(st + 128, n_sub)
                B = en - st
                caches_cur: list[tuple[torch.Tensor, torch.Tensor]] = []
                drop_masks: list[torch.Tensor | None] = [None] * n_v
                mw = is_wall[st:en]  # (B, P)
                mn = is_nl[st:en]
                mo = is_off_obs[st:en]

                for l in range(n_v):
                    kl = base_K[l][st:en]
                    vl = base_V[l][st:en]
                    if l not in layers_active or mode == "baseline":
                        caches_cur.append((kl, vl))
                    elif mode == "wall_V_zero":
                        v2 = torch.where(mw[:, None, :, None], torch.zeros_like(vl), vl)
                        caches_cur.append((kl, v2))
                    elif mode == "wall_V_mean":
                        pm = wall_V_mean[l].unsqueeze(0).expand(B, -1, -1, -1)
                        v2 = torch.where(mw[:, None, :, None], pm, vl)
                        caches_cur.append((kl, v2))
                    elif mode == "wall_V_xswap":
                        # Gather exact same-pos donor from full base_V[l] (N, 4, P, 32)
                        dn = donors_safe[st:en]  # (B, P)
                        hd = has_donor[st:en]    # (B, P)
                        # Advanced indexing: base_V[l][dn, :, arange(P), :] -> shape (B, P, 4, 32) -> transpose(1,2)
                        p_arange = torch.arange(P, device=device).unsqueeze(0).expand(B, P)
                        v_don = base_V[l][dn, :, p_arange, :].permute(0, 2, 1, 3)  # (B, 4, P, 32)
                        pm = wall_V_mean[l].unsqueeze(0).expand(B, -1, -1, -1)
                        v_rep = torch.where(hd[:, None, :, None], v_don, pm)
                        v2 = torch.where(mw[:, None, :, None], v_rep, vl)
                        caches_cur.append((kl, v2))
                    elif mode == "nl_V_xswap":
                        # Cross-maze swap on exact same NL positions (roll across full N)
                        idx_roll = (torch.arange(st, en, device=device) + 1) % n_eval
                        v_don = base_V[l][idx_roll]
                        v2 = torch.where(mn[:, None, :, None], v_don, vl)
                        caches_cur.append((kl, v2))
                    elif mode == "wall_KV_drop":
                        caches_cur.append((kl, vl))
                        drop_masks[l] = mw
                    elif mode == "offobs_KV_drop":
                        caches_cur.append((kl, vl))
                        drop_masks[l] = mo
                    else:
                        raise ValueError(mode)

                gen = torch.full((B, max_new), PAD_ID, dtype=torch.long, device=device)
                done = torch.zeros(B, dtype=torch.bool, device=device)
                nxt = sep_tok[st:en]
                pos = P
                for t in range(max_new):
                    if done.all():
                        break
                    lt, caches_cur = forward_cached_masked(model, nxt.unsqueeze(1), caches_cur, pos, drop_masks)
                    nxt = lt[:, -1].argmax(-1)
                    gen[:, t] = torch.where(done, torch.full_like(nxt, PAD_ID), nxt)
                    done |= (nxt == EOS_ID)
                    pos += 1
                gc = gen.cpu().numpy()
                for j in range(B):
                    o = simulate_qa_rollout(grids[st + j], 15, gc[j].tolist(), int(plens[st + j]))
                    if o == "exact_shortest":
                        exact += 1; reach += 1
                    elif o == "valid_suboptimal":
                        reach += 1
                    elif o == "wall_hit":
                        wall_h += 1
                    elif o == "wrong_stop":
                        stop_h += 1

        return {
            "exact": round(exact / n_sub * 100.0, 2),
            "reach": round(reach / n_sub * 100.0, 2),
            "wall_hit": round(wall_h / n_sub * 100.0, 2),
            "wrong_stop": round(stop_h / n_sub * 100.0, 2),
        }

    out: dict[str, Any] = {"wall_xswap_exact_pos_cov": round(wall_xswap_cov, 2), "modes": {}}
    for m in ["baseline", "wall_V_zero", "wall_V_mean", "wall_V_xswap", "wall_KV_drop", "nl_V_xswap", "offobs_KV_drop"]:
        out["modes"][m] = run_condition(m)

    if run_layer_bands:
        bands = {"L01_04": set(range(0, 4)), "L05_08": set(range(4, 8)), "L09_12": set(range(8, 12)), "L13_16": set(range(12, 16))}
        out["layer_bands"] = {}
        for m in ["wall_V_mean", "wall_KV_drop"]:
            out["layer_bands"][m] = {bn: run_condition(m, bset, n_sub=min(256, n_eval))["exact"] for bn, bset in bands.items()}

    return out


def fit_ridge_bin_f1(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, lam: float = 10.0) -> tuple[float, np.ndarray]:
    """Fast closed-form Ridge linear probe for binary label -> returns (F1%, pred_bool)."""
    Xtr = np.concatenate([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)], axis=1)
    Xte = np.concatenate([X_te, np.ones((len(X_te), 1), dtype=np.float32)], axis=1)
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1], dtype=np.float32)
    b = Xtr.T @ (2.0 * y_tr - 1.0)
    w = np.linalg.solve(A, b)
    scores = Xte @ w
    # Tune threshold on train for clean class-imbalance handling (shortest path ~20% of corridors)
    tr_scores = Xtr @ w
    best_th, best_tr_f1 = 0.0, -1.0
    for th in np.linspace(-0.8, 0.8, 33):
        p = tr_scores > th
        tp = float((p & (y_tr > 0.5)).sum())
        fp = float((p & (y_tr <= 0.5)).sum())
        fn = float((~p & (y_tr > 0.5)).sum())
        f1 = 2 * tp / max(1.0, 2 * tp + fp + fn)
        if f1 > best_tr_f1:
            best_tr_f1, best_th = f1, th
    pred = scores > best_th
    tp = float((pred & (y_te > 0.5)).sum())
    fp = float((pred & (y_te <= 0.5)).sum())
    fn = float((~pred & (y_te > 0.5)).sum())
    f1 = 2 * tp / max(1.0, 2 * tp + fp + fn) * 100.0
    return round(f1, 2), pred


@torch.no_grad()
def eval_wall_probing(
    model: QAMazeLM,
    qa_split: dict[str, Any],
    targets_np: np.ndarray,
    device: torch.device,
    n_mazes: int = 512,
    n_train: int = 384,
) -> dict[str, Any]:
    """Probe what information is stored inside prompt WALL(#) tokens across L1..L16 (causal prefill)."""
    plen = qa_split["prompt_len"]  # 249
    seqs = qa_split["seqs"][:n_mazes].to(device, dtype=torch.long)
    pr = seqs[:, :plen]  # (N, 249), includes <SEP> at 248
    grids = qa_split["raw_grids"][:n_mazes].numpy().reshape(n_mazes, 15, 15)
    tgts = targets_np[:n_mazes].reshape(n_mazes, 15, 15)
    a1_gt = (qa_split["seqs"][:n_mazes, plen].numpy().astype(np.int64) - 9)  # 0..3

    # Precompute S/G coords (N, 4)
    sg_coords = np.zeros((n_mazes, 4), dtype=np.float32)
    for i in range(n_mazes):
        sr, sc = np.argwhere(grids[i] == 2)[0]
        gr, gc = np.argwhere(grids[i] == 3)[0]
        sg_coords[i] = (sr, sc, gr, gc)

    # Forward prefill collecting hidden states (N, 17, 249, 128) [0=emb, 1..16=layers]
    # To save memory, store only grid 225 cells (indices 8+16r+c) + <SEP> (index 248) per layer!
    cell_idx = torch.tensor([8 + 16 * r + c for r in range(15) for c in range(15)], device=device)
    H_grid = np.empty((17, n_mazes, 225, 128), dtype=np.float32)
    H_sep = np.empty((17, n_mazes, 128), dtype=np.float32)

    for st in range(0, n_mazes, 128):
        en = min(st + 128, n_mazes)
        x = model.tok_emb(pr[st:en])
        H_grid[0, st:en] = x[:, cell_idx, :].float().cpu().numpy()
        H_sep[0, st:en] = x[:, plen - 1, :].float().cpu().numpy()
        v_idx = 1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(model.K_max):
                for blk in model.layers:
                    x, _ = blk(x, kv_cache=None, start_pos=0)
                    H_grid[v_idx, st:en] = x[:, cell_idx, :].float().cpu().numpy()
                    H_sep[v_idx, st:en] = x[:, plen - 1, :].float().cpu().numpy()
                    v_idx += 1

    # 1. Wall vs OBS L2 norm ratio at L4, L8, L12, L16
    is_wall_g = (grids.reshape(n_mazes, 225) == 0)
    is_obs_g = ~is_wall_g
    norm_ratios = {}
    for l in (4, 8, 12, 16):
        hn = np.linalg.norm(H_grid[l], axis=-1)  # (N, 225)
        w_n = float(hn[is_wall_g].mean())
        o_n = float(hn[is_obs_g].mean())
        norm_ratios[f"L{l}"] = {"wall_norm": round(w_n, 2), "obs_norm": round(o_n, 2), "ratio": round(w_n / max(1e-6, o_n), 3)}

    # 2. Causal downstream-adjacent wall mean -> corridor is_on_shortest_path!
    # For corridor (r, c), collect walls at causal-downstream 4 neighbors: (r, c+1), (r+1, c-1), (r+1, c), (r+1, c+1)
    # Also test full 8-neighbor walls for comparison (note upstream walls cannot see (r,c), so downstream-4 is the clean causal set!)
    def build_wall_avg_dataset(layer_arr: np.ndarray, mode_nbr: str = "down4") -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        """layer_arr: (N, 225, 128) -> returns (X_all, y_all, maze_cell_slices)."""
        offs = [(0, 1), (1, -1), (1, 0), (1, 1)] if mode_nbr == "down4" else [
            (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)
        ]
        # Build sparse averaging matrix per maze
        X_list, y_list, slices = [], [], []
        cur = 0
        for i in range(n_mazes):
            g2 = grids[i]
            t2 = tgts[i]
            h2 = layer_arr[i].reshape(15, 15, 128)
            xs_i, ys_i = [], []
            for r in range(15):
                for c in range(15):
                    if g2[r, c] == 0:
                        continue  # only corridor cells
                    nbrs = []
                    for dr, dc in offs:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < 15 and 0 <= nc < 15 and g2[nr, nc] == 0:
                            nbrs.append(h2[nr, nc])
                    if nbrs:
                        xs_i.append(np.mean(nbrs, axis=0))
                        ys_i.append(float(t2[r, c]))
            if xs_i:
                X_list.append(np.stack(xs_i, axis=0))
                y_list.append(np.array(ys_i, dtype=np.float32))
                slices.append((cur, cur + len(xs_i)))
                cur += len(xs_i)
            else:
                slices.append((cur, cur))
        return np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0), slices

    # Precompute corridor-cell split boundary
    # Also measure corridor own-vector F1 at L16 for reference!
    probe_res: dict[str, Any] = {}
    for mode_nbr in ("down4", "all8"):
        res_m: dict[str, Any] = {}
        # L0 control, L8, L16
        for l in (0, 8, 16):
            X, y, slices = build_wall_avg_dataset(H_grid[l], mode_nbr)
            tr_end = slices[n_train - 1][1]
            f1, pred_te = fit_ridge_bin_f1(X[:tr_end], y[:tr_end], X[tr_end:], y[tr_end:])
            # Exact maze reconstruction on held-out test mazes (only cells with >=1 neighbor wall)
            ex_cnt = 0
            for mi in range(n_train, n_mazes):
                a, b = slices[mi]
                if a == b:
                    continue
                if np.array_equal(pred_te[a - tr_end : b - tr_end], y[a:b] > 0.5):
                    ex_cnt += 1
            res_m[f"L{l}_F1"] = f1
            res_m[f"L{l}_exact"] = round(ex_cnt / (n_mazes - n_train) * 100.0, 2)

        # SharedWall probe (1 single linear classifier trained on L1..L16 jointly -> evaluated at L8 and L16!)
        # Subsample every 2nd layer L2,4,6,8,10,12,14,16 for fast exact training on 384 mazes
        X_sh_tr, y_sh_tr = [], []
        X_eval_layers = {}
        for l in (2, 4, 6, 8, 10, 12, 14, 16):
            X, y, slices = build_wall_avg_dataset(H_grid[l], mode_nbr)
            tr_end = slices[n_train - 1][1]
            # Subsample 25% of train rows per layer to keep solve instant (~30k x 128)
            X_sh_tr.append(X[:tr_end:4])
            y_sh_tr.append(y[:tr_end:4])
            if l in (8, 16):
                X_eval_layers[l] = (X[tr_end:], y[tr_end:])
        X_sh_tr_a = np.concatenate(X_sh_tr, axis=0)
        y_sh_tr_a = np.concatenate(y_sh_tr, axis=0)
        res_m["SharedWall_L8_F1"] = fit_ridge_bin_f1(X_sh_tr_a, y_sh_tr_a, X_eval_layers[8][0], X_eval_layers[8][1])[0]
        res_m["SharedWall_L16_F1"] = fit_ridge_bin_f1(X_sh_tr_a, y_sh_tr_a, X_eval_layers[16][0], X_eval_layers[16][1])[0]
        probe_res[mode_nbr] = res_m

    # Corridor own-state F1 at L16 (upper bound reference: does the prompt corridor itself know shortest path?)
    Xc_tr, yc_tr, Xc_te, yc_te = [], [], [], []
    for i in range(n_mazes):
        m_c = is_obs_g[i]
        hi = H_grid[16, i][m_c]
        yi = tgts[i].reshape(225)[m_c].astype(np.float32)
        if i < n_train:
            Xc_tr.append(hi); yc_tr.append(yi)
        else:
            Xc_te.append(hi); yc_te.append(yi)
    probe_res["corridor_own_L16_F1"] = fit_ridge_bin_f1(
        np.concatenate(Xc_tr), np.concatenate(yc_tr), np.concatenate(Xc_te), np.concatenate(yc_te)
    )[0]

    # 3. Global plan relay: mean wall hidden (L16) & bottom-2-rows wall mean (L16) vs <SEP> (L16) -> predict a_1 (4-class)
    def cls4_acc(X_tr, y_tr, X_te, y_te, lam=10.0):
        Y = np.eye(4, dtype=np.float32)[y_tr]
        Xtr = np.concatenate([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)], axis=1)
        Xte = np.concatenate([X_te, np.ones((len(X_te), 1), dtype=np.float32)], axis=1)
        W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1], dtype=np.float32), Xtr.T @ Y)
        return round(float(((Xte @ W).argmax(-1) == y_te).mean() * 100.0), 2)

    # Mean wall vector per maze at L16 (all walls, and bottom 3 rows r>=12 walls which saw >80% of maze!)
    w_mean_all = np.stack([H_grid[16, i][is_wall_g[i]].mean(axis=0) for i in range(n_mazes)], axis=0)
    bot_mask = np.zeros(225, dtype=bool); bot_mask[12 * 15 :] = True
    w_mean_bot = np.stack([H_grid[16, i][is_wall_g[i] & bot_mask].mean(axis=0) for i in range(n_mazes)], axis=0)
    obs_mean_bot = np.stack([H_grid[16, i][is_obs_g[i] & bot_mask].mean(axis=0) for i in range(n_mazes)], axis=0)

    a1_probe = {
        "wall_mean_all_L16": cls4_acc(w_mean_all[:n_train], a1_gt[:n_train], w_mean_all[n_train:], a1_gt[n_train:]),
        "wall_mean_bot3rows_L16": cls4_acc(w_mean_bot[:n_train], a1_gt[:n_train], w_mean_bot[n_train:], a1_gt[n_train:]),
        "obs_mean_bot3rows_L16": cls4_acc(obs_mean_bot[:n_train], a1_gt[:n_train], obs_mean_bot[n_train:], a1_gt[n_train:]),
        "sep_L16": cls4_acc(H_sep[16, :n_train], a1_gt[:n_train], H_sep[16, n_train:], a1_gt[n_train:]),
    }

    # 4. Header S/G coordinate relay R^2 from individual wall tokens at L16 (sample 10 walls per maze)
    rng = np.random.default_rng(42)
    Xw_tr, Ysg_tr, Xw_te, Ysg_te = [], [], [], []
    for i in range(n_mazes):
        ws = np.flatnonzero(is_wall_g[i])
        pick = rng.choice(ws, size=min(16, len(ws)), replace=False)
        for p in pick:
            if i < n_train:
                Xw_tr.append(H_grid[16, i, p]); Ysg_tr.append(sg_coords[i])
            else:
                Xw_te.append(H_grid[16, i, p]); Ysg_te.append(sg_coords[i])
    Xw_tr_a, Ysg_tr_a = np.stack(Xw_tr), np.stack(Ysg_tr)
    Xw_te_a, Ysg_te_a = np.stack(Xw_te), np.stack(Ysg_te)
    Xtr_b = np.concatenate([Xw_tr_a, np.ones((len(Xw_tr_a), 1), dtype=np.float32)], axis=1)
    Xte_b = np.concatenate([Xw_te_a, np.ones((len(Xw_te_a), 1), dtype=np.float32)], axis=1)
    W_sg = np.linalg.solve(Xtr_b.T @ Xtr_b + 10.0 * np.eye(129, dtype=np.float32), Xtr_b.T @ Ysg_tr_a)
    pred_sg = Xte_b @ W_sg
    ss_res = ((pred_sg - Ysg_te_a) ** 2).sum(axis=0)
    ss_tot = ((Ysg_te_a - Ysg_te_a.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    r2_sg = 1.0 - ss_res / np.maximum(ss_tot, 1e-8)

    return {
        "norm_ratios": norm_ratios,
        "path_probe": probe_res,
        "a1_probe": a1_probe,
        "sg_r2_L16": {
            "S_r2": round(float(r2_sg[:2].mean()), 4),
            "G_r2": round(float(r2_sg[2:].mean()), 4),
            "mean_r2": round(float(r2_sg.mean()), 4),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arch", type=str, required=True, choices=["ouro-1x16", "ouro-2x8", "ouro-4x4", "deep-16"])
    p.add_argument("--scales", type=str, default="100k,300k,1M")
    p.add_argument("--seeds", type=str, default="0,42,123")
    p.add_argument("--n_eval", type=int, default=512)
    p.add_argument("--out_json", type=str, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits, _ = load_maze_dataset(str(ROOT / "data/maze15_master_100k.pt"))
    sp_id = splits["test_id"].slice(args.n_eval)
    qa_id = convert_maze_split_to_qa(sp_id.tokens, sp_id.targets, sp_id.path_lengths, 15, prompt_format="obs225")
    targets_np = sp_id.targets.numpy()

    scale_dirs = {
        "100k": ROOT / "outputs/maze15_qa_lm_obs225_100k_40k",
        "300k": ROOT / "outputs/maze15_qa_lm_obs225_300k_40k",
        "1M": ROOT / "outputs/maze15_qa_lm_obs225_1m_40k",
    }
    scales = [s.strip() for s in args.scales.split(",")]
    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    results: dict[str, Any] = {"arch": args.arch, "n_eval": args.n_eval, "scales": {}}
    for sc in scales:
        results["scales"][sc] = {}
        for s in seeds:
            ck_path = scale_dirs[sc] / f"{args.arch}_d128_h4_s{s}/checkpoint_best_val.pt"
            ck = torch.load(ck_path, map_location=device, weights_only=False)
            model = QAMazeLM(QAMazeLMConfig.from_dict(ck["model_config"])).to(device).eval()
            model.load_state_dict(ck["model"])

            kv_res = eval_kv_interventions(
                model, qa_id, targets_np, device, n_eval=args.n_eval, run_layer_bands=(sc == "1M")
            )
            probe_res = (
                eval_wall_probing(model, qa_id, targets_np, device, n_mazes=args.n_eval)
                if sc in ("100k", "1M")
                else None
            )
            results["scales"][sc][str(s)] = {"kv": kv_res, "probe": probe_res}
            m = kv_res["modes"]
            p_str = (
                f" | down4 L16={probe_res['path_probe']['down4']['L16_F1']:.1f} ShL8={probe_res['path_probe']['down4']['SharedWall_L8_F1']:.1f} "
                f"a1(Wbot/SEP)={probe_res['a1_probe']['wall_mean_bot3rows_L16']:.1f}/{probe_res['a1_probe']['sep_L16']:.1f} "
                f"wNormR={probe_res['norm_ratios']['L16']['ratio']:.2f}"
                if probe_res
                else ""
            )
            print(
                f"[{args.arch:9s} {sc:4s} s{s:3d}] base={m['baseline']['exact']:5.1f} | "
                f"Vzero={m['wall_V_zero']['exact']:5.1f} Vmean={m['wall_V_mean']['exact']:5.1f} "
                f"Vxswap={m['wall_V_xswap']['exact']:5.1f} KVdrop={m['wall_KV_drop']['exact']:5.1f} | "
                f"NLx={m['nl_V_xswap']['exact']:5.1f} OffDrop={m['offobs_KV_drop']['exact']:5.1f}{p_str}",
                flush=True,
            )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
