#!/usr/bin/env python3
"""8-Model Unified Fair Wall-Register Evaluation (Core-4 + 4 Iso-Param / Soft-Sharing Controls).

Disentangles Loop (weight sharing) vs Parameter Count on 100k global 2D mazes:
  Core-4 (already trained):
    1. ouro-1x16 (dim=128, h=4,  0.214M)
    2. ouro-2x8  (dim=128, h=4,  0.427M)
    3. ouro-4x4  (dim=128, h=4,  0.854M)
    4. deep-16   (dim=128, h=4,  3.413M)
  4 New Controls:
    5. ouro-1x16 (dim=512, h=16, 3.216M) -- Large Loop 1 (iso-param w/ deep-16)
    6. ouro-2x8  (dim=384, h=12, 3.543M) -- Large Loop 2 (iso-param w/ deep-16)
    7. basis2-16 (dim=128, h=4,  0.431M) -- Iso-dim + Iso-param Soft Sharing (vs ouro-2x8)
    8. deep-16   (dim=64,  h=2,  0.854M) -- Small Untied (iso-param w/ ouro-4x4, d_head=32)

Metrics (all GPU-accelerated):
  1. Full generalization benchmarks (n=4,096): test_id, test_ood_d50, test_ood_d58, zeroshot_19x19
  2. IDENTICAL-TARGET Fair Linear Probing on test_id[:256] (ZERO base-rate confound!):
     - Target: exact corridor OnPath (0/1) for every corridor cell
     - Corridor Probe: h_corr(r,c) -> y(r,c) (cell F1 & full-maze Exact Match%)
     - Wall-Only Probe: ONLY 8-neighbor wall states around (r,c) (non-walls zeroed) -> y(r,c) (cell F1 & full-maze Exact Match%)
     - Shared Wall Probe (adj_on_path L1..L16 single head) for basis-alignment continuity
  3. Wall Attention Geometry on test_id[:256] (L1..L16 avg): c2w_tot, c2w_d1, c2w_d3p, w2w_other, w2w_self
  4. Wall Interventions on test_id[:256]: block_w2w, block_w_read_c, block_c_read_w, freeze_L8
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
OUT_JSON = ROOT / "outputs/analysis/wall_register_8model_controls_summary.json"

ROSTER = [
    ("ouro-1x16_d128", ROOT / "outputs/maze15_master_100k/ouro-1x16_d128_h4_s42/checkpoint_best_val.pt"),
    ("ouro-2x8_d128",  ROOT / "outputs/maze15_master_100k/ouro-2x8_d128_h4_s42/checkpoint_best_val.pt"),
    ("ouro-4x4_d128",  ROOT / "outputs/maze15_master_100k/ouro-4x4_d128_h4_s42/checkpoint_best_val.pt"),
    ("deep-16_d128",   ROOT / "outputs/maze15_master_100k/deep-16_d128_h4_s42/checkpoint_best_val.pt"),
    ("ouro-1x16_d512", ROOT / "outputs/maze15_master_100k_regctrl/ouro-1x16_d512_h16_s42/checkpoint_best_val.pt"),
    ("ouro-2x8_d384",  ROOT / "outputs/maze15_master_100k_regctrl/ouro-2x8_d384_h12_s42/checkpoint_best_val.pt"),
    ("basis2-16_d128", ROOT / "outputs/maze15_master_100k_regctrl/basis2-16_d128_h4_s42/checkpoint_best_val.pt"),
    ("deep-16_d64",    ROOT / "outputs/maze15_master_100k_regctrl/deep-16_d64_h2_s42/checkpoint_best_val.pt"),
]

NEIGHBORS_8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def load_ckpt(path: Path) -> tuple[nn.Module, int]:
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = ModelConfig.from_dict(ck["model_config"])
    m = build_model(cfg).to(DEVICE)
    m.load_state_dict(ck["model"])
    m.eval()
    n_params = sum(p.numel() for p in m.parameters())
    return m, n_params


def get_layer_sequence(model: nn.Module) -> list[nn.Module]:
    if isinstance(model, LoopedMazeTransformer):
        return [blk for _ in range(model.K_max) for blk in model.layers]
    return list(model.layers)


@torch.no_grad()
def eval_split_exact(model: nn.Module, split: MazeSplit, batch_size: int = 128) -> float:
    N = len(split.tokens)
    ok = 0
    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        xb = split.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = split.targets[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        preds = logits.argmax(dim=-1)
        valid = yb != -100
        ok += int(((preds == yb) | (~valid)).all(dim=-1).sum().item())
    return round(ok / N * 100.0, 2)


@torch.no_grad()
def collect_states_and_geom(
    model: nn.Module, split: MazeSplit, n_samples: int, compute_geom: bool = False
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return H on CPU float32 of shape (17, N, S, D) and averaged wall attention geometry."""
    sub = split.slice(n_samples)
    N, S = sub.tokens.shape
    g = sub.grid_size
    D = model.dim
    H_out = torch.empty((17, N, S, D), dtype=torch.float32)
    seq = get_layer_sequence(model)

    coords = torch.tensor([(r, c) for r in range(g) for c in range(g)], device=DEVICE, dtype=torch.long)
    mdist = (coords[:, None, :] - coords[None, :, :]).abs().sum(-1)
    d1_m = (mdist == 1)
    d2_m = (mdist == 2)
    d3p_m = (mdist >= 3)
    eye_m = torch.eye(S, device=DEVICE, dtype=torch.bool)
    geom_accum = {k: 0.0 for k in ["c2w_tot", "c2w_d1", "c2w_d2", "c2w_d3p", "w2c_tot", "w2c_d1", "w2w_other", "w2w_self"]}

    bs = 64
    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        is_w = (xb == 0)
        is_c = ~is_w
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = model.token_embeddings(xb)
            H_out[0, st:en] = x.float().cpu()
            for l_idx, blk in enumerate(seq, start=1):
                if compute_geom:
                    x, attn = blk(x, return_attn=True, attn_mask=None)
                    a = attn.float().mean(dim=1)  # (B, S, S)
                    for bi in range(a.shape[0]):
                        w = is_w[bi]
                        c = is_c[bi]
                        ac = a[bi][c]
                        aw = a[bi][w]
                        geom_accum["c2w_tot"]   += float(ac[:, w].sum(-1).mean().item())
                        geom_accum["c2w_d1"]    += float((a[bi] * (c[:, None] & w[None, :] & d1_m)).sum(-1)[c].mean().item())
                        geom_accum["c2w_d2"]    += float((a[bi] * (c[:, None] & w[None, :] & d2_m)).sum(-1)[c].mean().item())
                        geom_accum["c2w_d3p"]   += float((a[bi] * (c[:, None] & w[None, :] & d3p_m)).sum(-1)[c].mean().item())
                        geom_accum["w2c_tot"]   += float(aw[:, c].sum(-1).mean().item())
                        geom_accum["w2c_d1"]    += float((a[bi] * (w[:, None] & c[None, :] & d1_m)).sum(-1)[w].mean().item())
                        geom_accum["w2w_other"] += float((a[bi] * (w[:, None] & w[None, :] & (~eye_m))).sum(-1)[w].mean().item())
                        geom_accum["w2w_self"]  += float(a[bi].diagonal()[w].mean().item())
                else:
                    x = blk(x, return_attn=False, attn_mask=None)
                H_out[l_idx, st:en] = x.float().cpu()

    geom_avg = {k: round(v / (N * 16) * 100.0, 2) for k, v in geom_accum.items()} if compute_geom else {}
    return H_out, geom_avg


def build_wall8_features_for_corridors(H_layer: torch.Tensor, tokens: torch.Tensor, g: int) -> torch.Tensor:
    """For every cell (r, c), build (N, S, 8*D) concatenating ONLY wall-cell states among its 8 neighbors."""
    N, S, D = H_layer.shape
    H_grid = H_layer.view(N, g, g, D)
    is_w = (tokens == 0).view(N, g, g, 1).to(H_layer.dtype)
    H_wall_only = H_grid * is_w  # strictly zero on every corridor / S / G cell!
    H_pad = F.pad(H_wall_only.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0.0)  # (N, D, g+2, g+2)
    feats = []
    for dr, dc in NEIGHBORS_8:
        sl = H_pad[:, :, 1 + dr : 1 + dr + g, 1 + dc : 1 + dc + g]  # (N, D, g, g)
        feats.append(sl.permute(0, 2, 3, 1).reshape(N, S, D))
    return torch.cat(feats, dim=-1)  # (N, S, 8*D)


def fit_corridor_probe_gpu(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    te_maze_ids: torch.Tensor,
    n_te_mazes: int,
    reg: float = 1e-2,
) -> tuple[float, float]:
    """Fit L2-regularized logistic probe on GPU -> returns (cell_F1%, full_maze_Exact%)."""
    Xtr = X_tr.to(DEVICE, dtype=torch.float32)
    ytr = y_tr.to(DEVICE, dtype=torch.float32)
    Xte = X_te.to(DEVICE, dtype=torch.float32)
    yte = y_te.to(DEVICE, dtype=torch.float32)
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp_min(1e-5)
    Xtr_n = (Xtr - mu) / sd
    Xte_n = (Xte - mu) / sd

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
    with torch.no_grad():
        pred = (lin(Xte_n).squeeze(-1) > 0).float()
        tp = float(((pred == 1) & (yte == 1)).sum().item())
        fp = float(((pred == 1) & (yte == 0)).sum().item())
        fn = float(((pred == 0) & (yte == 1)).sum().item())
        f1 = (2.0 * tp / max(1.0, 2.0 * tp + fp + fn)) * 100.0
        # Full-maze Exact Match%
        errs = (pred != yte).cpu().numpy()
        mids = te_maze_ids.numpy()
        maze_has_err = np.zeros(n_te_mazes, dtype=bool)
        np.logical_or.at(maze_has_err, mids, errs)
        exact = float((~maze_has_err).mean() * 100.0)
    return round(f1, 2), round(exact, 2)


def build_adj_wall_targets(split: MazeSplit, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    sub = split.slice(n_samples)
    g = sub.grid_size
    toks = sub.tokens.numpy()
    tgts = sub.targets.numpy()
    N, S = toks.shape
    is_adj = np.zeros((N, S), dtype=bool)
    adj_on = np.zeros((N, S), dtype=np.int64)
    for i in range(N):
        t2 = toks[i].reshape(g, g)
        y2 = tgts[i].reshape(g, g)
        for r in range(g):
            for c in range(g):
                if t2[r, c] != 0:
                    continue
                nbs = [(r+dr, c+dc) for dr, dc in ((-1,0),(1,0),(0,-1),(0,1))
                       if 0 <= r+dr < g and 0 <= c+dc < g and t2[r+dr, c+dc] != 0]
                if not nbs:
                    continue
                idx = r * g + c
                is_adj[i, idx] = True
                if any(y2[nr, nc] == 1 for nr, nc in nbs):
                    adj_on[i, idx] = 1
    return is_adj, adj_on


def fit_shared_wall_probe_gpu(
    H_tr: torch.Tensor, mask_tr: np.ndarray, y_tr: np.ndarray,
    H_te: torch.Tensor, mask_te: np.ndarray, y_te: np.ndarray,
) -> list[float]:
    m_tr = torch.from_numpy(mask_tr)
    m_te = torch.from_numpy(mask_te)
    rng = np.random.default_rng(42)
    xs_sub, ys_sub = [], []
    y_tr_t = torch.from_numpy(y_tr[mask_tr]).float()
    n_tok = len(y_tr_t)
    for l in range(1, 17):
        idx = rng.choice(n_tok, size=min(4096, n_tok), replace=False)
        xs_sub.append(H_tr[l][m_tr][idx])
        ys_sub.append(y_tr_t[idx])
    Xtr = torch.cat(xs_sub, dim=0).to(DEVICE)
    ytr = torch.cat(ys_sub, dim=0).to(DEVICE)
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
        loss = F.binary_cross_entropy_with_logits(lg, ytr) + 1e-2 * lin.weight.pow(2).sum() / Xtr.shape[1]
        loss.backward()
        return loss

    opt.step(closure)
    f1s = []
    yte = torch.from_numpy(y_te[mask_te]).float().to(DEVICE)
    with torch.no_grad():
        for l in range(1, 17):
            Xte_n = (H_te[l][m_te].to(DEVICE) - mu) / sd
            pred = (lin(Xte_n).squeeze(-1) > 0).float()
            tp = float(((pred == 1) & (yte == 1)).sum().item())
            fp = float(((pred == 1) & (yte == 0)).sum().item())
            fn = float(((pred == 0) & (yte == 1)).sum().item())
            f1s.append(round((2.0 * tp / max(1.0, 2.0 * tp + fp + fn)) * 100.0, 2))
    return f1s


@torch.no_grad()
def eval_interventions_gpu(model: nn.Module, split: MazeSplit, n_samples: int) -> dict[str, float]:
    sub = split.slice(n_samples)
    N, S = sub.tokens.shape
    seq = get_layer_sequence(model)
    eye_m = torch.eye(S, device=DEVICE, dtype=torch.bool)
    res: dict[str, float] = {}

    # freeze_L8
    ok = 0
    for st in range(0, N, 64):
        en = min(st + 64, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sub.targets[st:en].to(DEVICE, dtype=torch.long)
        is_w = (xb == 0).unsqueeze(-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = model.token_embeddings(xb)
            frozen_w = None
            for l_idx, blk in enumerate(seq, start=1):
                x = blk(x, return_attn=False, attn_mask=None)
                if l_idx == 8:
                    frozen_w = x.clone()
                elif l_idx > 8 and frozen_w is not None:
                    x = torch.where(is_w, frozen_w, x)
            preds = model.out_proj(model.norm(x)).argmax(dim=-1)
        valid = yb != -100
        ok += int(((preds == yb) | (~valid)).all(dim=-1).sum().item())
    res["freeze_L8"] = round(ok / N * 100.0, 2)

    # attention mask ablations
    for mode in ["block_w2w", "block_w_read_c", "block_c_read_w"]:
        ok = 0
        for st in range(0, N, 64):
            en = min(st + 64, N)
            xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
            yb = sub.targets[st:en].to(DEVICE, dtype=torch.long)
            B = xb.shape[0]
            is_w = (xb == 0)
            is_c = ~is_w
            allow = torch.ones((B, S, S), device=DEVICE, dtype=torch.bool)
            if mode == "block_w2w":
                allow &= ~(is_w[:, :, None] & is_w[:, None, :] & (~eye_m[None]))
            elif mode == "block_w_read_c":
                allow &= ~(is_w[:, :, None] & is_c[:, None, :])
            elif mode == "block_c_read_w":
                allow &= ~(is_c[:, :, None] & is_w[:, None, :])
            mask = allow.unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = model.token_embeddings(xb)
                for blk in seq:
                    x = blk(x, return_attn=False, attn_mask=mask)
                preds = model.out_proj(model.norm(x)).argmax(dim=-1)
            valid = yb != -100
            ok += int(((preds == yb) | (~valid)).all(dim=-1).sum().item())
        res[mode] = round(ok / N * 100.0, 2)
    return res


def main() -> None:
    t0 = time.time()
    splits, _ = load_maze_dataset(DATA_PATH)
    tr_sp = splits["val_id"]
    te_sp = splits["test_id"]
    n_tr, n_te = 384, 256
    g = 15

    tr_tok = tr_sp.tokens[:n_tr]
    te_tok = te_sp.tokens[:n_te]
    tr_c_mask = (tr_tok != 0)
    te_c_mask = (te_tok != 0)
    tr_y_corr = (tr_sp.targets[:n_tr] == 1)[tr_c_mask]
    te_y_corr = (te_sp.targets[:n_te] == 1)[te_c_mask]
    te_maze_ids = torch.arange(n_te).unsqueeze(1).expand(n_te, g * g)[te_c_mask]

    tr_adj_m, tr_adj_y = build_adj_wall_targets(tr_sp, n_tr)
    te_adj_m, te_adj_y = build_adj_wall_targets(te_sp, n_te)

    # Probe key layers for identical-target Wall-vs-Corridor comparison
    probe_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16]

    out: dict[str, Any] = {
        "probe_train": f"val_id[:{n_tr}]",
        "probe_test": f"test_id[:{n_te}]",
        "corridor_pos_rate_pct": round(float(te_y_corr.float().mean().item() * 100.0), 2),
        "probe_layers": probe_layers,
        "models": {},
    }

    for label, ckpt_path in ROSTER:
        tm = time.time()
        m, n_params = load_ckpt(ckpt_path)

        # 1. Full 4,096 generalization benchmarks
        bench = {
            spn: eval_split_exact(m, splits[spn])
            for spn in ["test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19"]
        }

        # 2. Collect L0..L16 hidden states + test_id attention geometry
        H_tr, _ = collect_states_and_geom(m, tr_sp, n_tr, compute_geom=False)
        H_te, geom = collect_states_and_geom(m, te_sp, n_te, compute_geom=True)

        # 3. IDENTICAL-TARGET Fair Linear Probing: Corridor-Only vs Wall-8nb-Only -> exact y_corr(r,c)!
        corr_f1, corr_ex = {}, {}
        wall8_f1, wall8_ex = {}, {}
        for l in probe_layers:
            cf1, cex = fit_corridor_probe_gpu(
                H_tr[l][tr_c_mask], tr_y_corr,
                H_te[l][te_c_mask], te_y_corr,
                te_maze_ids, n_te,
            )
            W_tr = build_wall8_features_for_corridors(H_tr[l], tr_tok, g)[tr_c_mask]
            W_te = build_wall8_features_for_corridors(H_te[l], te_tok, g)[te_c_mask]
            wf1, wex = fit_corridor_probe_gpu(
                W_tr, tr_y_corr, W_te, te_y_corr, te_maze_ids, n_te
            )
            corr_f1[str(l)] = cf1
            corr_ex[str(l)] = cex
            wall8_f1[str(l)] = wf1
            wall8_ex[str(l)] = wex

        # 4. Shared wall probe (L1..L16 single head) & interventions
        w_shared = fit_shared_wall_probe_gpu(H_tr, tr_adj_m, tr_adj_y, H_te, te_adj_m, te_adj_y)
        interv = eval_interventions_gpu(m, te_sp, n_te)

        out["models"][label] = {
            "params": n_params,
            "dim": m.dim,
            "bench_4096": bench,
            "fair_corr_f1": corr_f1,
            "fair_corr_exact": corr_ex,
            "fair_wall8_f1": wall8_f1,
            "fair_wall8_exact": wall8_ex,
            "wall_shared_f1": w_shared,
            "attn_geom_avg": geom,
            "interventions": interv,
        }
        print(
            f"[{label:15s} {n_params/1e6:5.3f}M] "
            f"id={bench['test_id']:5.1f} d50={bench['test_ood_d50']:5.1f} d58={bench['test_ood_d58']:5.1f} 19x19={bench['zeroshot_19x19']:5.1f} | "
            f"FAIR Wall8->Corr[L4={wall8_f1['4']:4.1f}(C={corr_f1['4']:4.1f}) L8={wall8_f1['8']:4.1f}(C={corr_f1['8']:4.1f}) L16={wall8_f1['16']:4.1f}/Ex={wall8_ex['16']:4.1f}%] | "
            f"ShW[L8={w_shared[7]:4.1f} L16={w_shared[-1]:4.1f}] | "
            f"c2w_d3p={geom['c2w_d3p']:4.1f} w2w={geom['w2w_other']:4.1f} self={geom['w2w_self']:3.1f} | "
            f"blk_w2w={interv['block_w2w']:4.1f}% ({time.time()-tm:.1f}s)",
            flush=True,
        )
        del m, H_tr, H_te
        torch.cuda.empty_cache()

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
