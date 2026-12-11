#!/usr/bin/env python3
"""Evaluate 3-seed (0, 42, 123) static_wall + 3x3 Spatial Anchor Registers (n_registers=9,
register_pos_mode='grid') and compare directly against static_wall (R=0), static_wall + R=8
(positionless), and global (R=0).

Metrics:
  1. Full n=4,096 Exact% benchmarks (test_id, test_ood_d50, test_ood_d58, zeroshot_19x19)
  2. Causal interventions on ood_d50[:256]:
     - block_c2reg, freeze_L0, freeze_L4, rewind_L12_from_L4, swap_xmaze_L4, swap_xmaze_L8
  3. Anchor register diagnostics on test_id[:256] (L8 & L16):
     - Cross-maze cosine similarity (low = maze-specific memory, ~0.98 = global sink)
     - Reg/Corr L2 norm ratio, Corridor Max/Med norm cleanup
     - Anchor Linear Probe: can each anchor token h_reg[k] predict its own 5x5 tile's path-cell
       count (R^2) and global shortest-path length (R^2)?

Output:
  - outputs/analysis/static_wall_grid9_3seed_summary.json
"""
from __future__ import annotations

import json
import math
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

from loopinmaze.config import CORE4_ARCHS, ModelConfig
from loopinmaze.data import MazeSplit, load_maze_dataset
from loopinmaze.model import LoopedMazeTransformer, build_model
from scripts.eval_wall_probe_v2 import get_layer_sequence, ridge_r2_gpu

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_PATH = ROOT / "data/maze15_master_100k.pt"
GRID9_ROOT = ROOT / "outputs/maze15_master_100k_static_wall_grid9"
OUT_JSON = ROOT / "outputs/analysis/static_wall_grid9_3seed_summary.json"
SEEDS = [0, 42, 123]


def load_ckpt(path: Path) -> torch.nn.Module:
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = build_model(ModelConfig.from_dict(ck["model_config"])).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m


@torch.no_grad()
def eval_split_exact(model: torch.nn.Module, sp: MazeSplit, bs: int = 256) -> float:
    N = len(sp.tokens)
    ok = 0
    for st in range(0, N, bs):
        xb = sp.tokens[st : st + bs].to(DEVICE, dtype=torch.long)
        yb = sp.targets[st : st + bs].to(DEVICE, dtype=torch.long)
        valid = yb != -100
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds = model(xb).argmax(dim=-1)
        ok += int(((preds == yb) | (~valid)).all(dim=-1).sum().item())
    return round(ok / N * 100.0, 2)


@torch.no_grad()
def eval_interventions_d50(model: torch.nn.Module, sp_d50: MazeSplit, n_samples: int = 256) -> dict[str, Any]:
    sub = sp_d50.slice(n_samples)
    N, S = sub.tokens.shape
    R = model.cfg.n_registers
    S_tot = S + R
    seq = get_layer_sequence(model)

    def run_mode(mode: str) -> tuple[float, torch.Tensor]:
        ok = 0
        preds_all = []
        for st in range(0, N, 64):
            xb = sub.tokens[st : st + 64].to(DEVICE, dtype=torch.long)
            yb = sub.targets[st : st + 64].to(DEVICE, dtype=torch.long)
            B = xb.shape[0]
            is_w = (xb == 0)
            is_c = ~is_w

            attn_mask = None
            if mode == "block_c2reg":
                allow = torch.ones((B, S_tot, S_tot), dtype=torch.bool, device=DEVICE)
                allow[:, :S, S:] &= ~is_c[:, :, None]
                attn_mask = allow.unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x0 = model.token_embeddings(xb)
                regs0 = model.register_tokens.expand(B, -1, -1).to(x0.dtype)
                need_clean = mode in ("rewind_L12_from_L4", "swap_xmaze_L4", "swap_xmaze_L8")
                clean_regs = {}
                if need_clean:
                    xc = torch.cat([x0, regs0], dim=1)
                    for li, blk in enumerate(seq, start=1):
                        xc = blk(xc, return_attn=False, attn_mask=None, n_registers=R)
                        xc = torch.cat([torch.where(is_w.unsqueeze(-1), x0, xc[:, :S]), xc[:, S:]], dim=1)
                        if li in (4, 8):
                            clean_regs[li] = xc[:, S:].clone()

                x = torch.cat([x0, regs0], dim=1)
                frozen = regs0.clone() if mode == "freeze_L0" else None
                for li, blk in enumerate(seq, start=1):
                    if mode == "freeze_L0":
                        x = torch.cat([x[:, :S], frozen], dim=1)
                    elif mode == "freeze_L4" and li > 4:
                        x = torch.cat([x[:, :S], frozen], dim=1)
                    elif mode == "rewind_L12_from_L4" and li == 13:
                        x = torch.cat([x[:, :S], clean_regs[4]], dim=1)
                    elif mode == "swap_xmaze_L4" and li == 5:
                        x = torch.cat([x[:, :S], torch.roll(clean_regs[4], shifts=1, dims=0)], dim=1)
                    elif mode == "swap_xmaze_L8" and li == 9:
                        x = torch.cat([x[:, :S], torch.roll(clean_regs[8], shifts=1, dims=0)], dim=1)

                    x = blk(x, return_attn=False, attn_mask=attn_mask, n_registers=R)
                    x = torch.cat([torch.where(is_w.unsqueeze(-1), x0, x[:, :S]), x[:, S:]], dim=1)
                    if mode == "freeze_L4" and li == 4:
                        frozen = x[:, S:].clone()
                preds = model.out_proj(model.norm(x[:, :S])).argmax(dim=-1)
            valid = yb != -100
            ok += int(((preds == yb) | (~valid)).all(dim=-1).sum().item())
            preds_all.append(preds.cpu())
        return round(ok / N * 100.0, 2), torch.cat(preds_all, dim=0)

    clean_ex, clean_p = run_mode("clean")
    valid_all = sub.targets != -100
    res: dict[str, Any] = {"clean": clean_ex}
    for mode in ("block_c2reg", "freeze_L0", "freeze_L4", "rewind_L12_from_L4", "swap_xmaze_L4", "swap_xmaze_L8"):
        ex, pp = run_mode(mode)
        flip = float(((pp != clean_p) & valid_all).float().sum().item() / valid_all.float().sum().item() * 100.0)
        res[mode] = {"delta_exact": round(ex - clean_ex, 2), "flip_pct": round(flip, 3)}
    return res


@torch.no_grad()
def eval_anchor_diagnostics_and_probes(model: torch.nn.Module, val_sp: MazeSplit, test_sp: MazeSplit) -> dict[str, Any]:
    """Collect anchor register states on val_id[:384] & test_id[:256], compute:
      - Cross-maze cosine similarity per anchor (L8, L16)
      - Reg/Corr norm ratio & Corridor Max/Med (mean across all layers & L16)
      - Linear probe from each anchor h_reg[k] -> its own 5x5 tile's path-cell count (R^2)
        and global maze path length (R^2)
    """
    R = model.cfg.n_registers  # 9 = 3x3

    def collect(sp: MazeSplit, n: int, track_norms: bool) -> tuple[dict[int, torch.Tensor], dict[str, float]]:
        sub = sp.slice(n)
        D = model.cfg.dim
        reg_states = {8: torch.empty((n, R, D), dtype=torch.float32), 16: torch.empty((n, R, D), dtype=torch.float32)}
        all_mx, l16_mx, reg_ratio_l8, reg_ratio_l16 = [], [], [], []
        for st in range(0, n, 64):
            en = min(st + 64, n)
            xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
            is_c = xb != 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                states = model(xb, return_states=True)["states"]
            reg_states[8][st:en] = states[7][:, 225:].float().cpu()
            reg_states[16][st:en] = states[15][:, 225:].float().cpu()
            if track_norms:
                for li, h in enumerate(states):
                    hf = h.float()
                    cnrm = hf[:, :225].norm(dim=-1)
                    rnrm = hf[:, 225:].norm(dim=-1)
                    for bi in range(en - st):
                        cn = cnrm[bi, is_c[bi]]
                        med = cn.median().item() + 1e-6
                        mx = cn.max().item() / med
                        all_mx.append(mx)
                        if li == 7:
                            reg_ratio_l8.append(rnrm[bi].mean().item() / (cn.mean().item() + 1e-6))
                        elif li == 15:
                            l16_mx.append(mx)
                            reg_ratio_l16.append(rnrm[bi].mean().item() / (cn.mean().item() + 1e-6))
        stats = {}
        if track_norms:
            stats = {
                "mean_corr_max_over_med": round(float(np.mean(all_mx)), 3),
                "l16_corr_max_over_med": round(float(np.mean(l16_mx)), 3),
                "l8_reg_over_corr_norm": round(float(np.mean(reg_ratio_l8)), 3),
                "l16_reg_over_corr_norm": round(float(np.mean(reg_ratio_l16)), 3),
            }
        return reg_states, stats

    tr_reg, _ = collect(val_sp, 384, track_norms=False)
    te_reg, norm_stats = collect(test_sp, 256, track_norms=True)

    def build_tile_targets(sp: MazeSplit, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        targs = (sp.targets[:n] == 1).float().view(n, 15, 15)  # (N, 15, 15)
        # 3x3 tiles of 5x5 cells -> (N, 9) path cell counts inside each anchor's 5x5 tile
        tiles = targs.view(n, 3, 5, 3, 5).sum(dim=(2, 4)).reshape(n, 9, 1)
        plen = targs.sum(dim=(1, 2), keepdim=True).reshape(n, 1, 1).expand(n, 9, 1).clone()
        return tiles, plen

    tr_tiles, tr_plen = build_tile_targets(val_sp, 384)
    te_tiles, te_plen = build_tile_targets(test_sp, 256)

    diag: dict[str, Any] = {**norm_stats}
    for l in (8, 16):
        # Cross-maze cosine similarity (averaged across the 9 anchors)
        mat = F.normalize(te_reg[l], dim=-1)  # (N, 9, D)
        cos_per_anchor = []
        N = mat.shape[0]
        off_mask = ~torch.eye(N, dtype=torch.bool)
        for k in range(R):
            sim = mat[:, k] @ mat[:, k].T
            cos_per_anchor.append(float(sim[off_mask].mean().item()))
        diag[f"L{l}_xmaze_cos"] = round(float(np.mean(cos_per_anchor)), 4)

        # Anchor probes (pooled across all 9 anchors: each anchor predicts ITS OWN 5x5 tile's path count)
        Xtr = tr_reg[l].reshape(-1, tr_reg[l].shape[-1])
        Xte = te_reg[l].reshape(-1, te_reg[l].shape[-1])
        diag[f"L{l}_own_tile_count_r2"] = ridge_r2_gpu(Xtr, tr_tiles.reshape(-1, 1), Xte, te_tiles.reshape(-1, 1))
        diag[f"L{l}_global_plen_r2"] = ridge_r2_gpu(Xtr, tr_plen.reshape(-1, 1), Xte, te_plen.reshape(-1, 1))
    return diag


def agg(vals: list[float], dec: int = 2) -> dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), dec), "std": round(float(arr.std(ddof=0)), dec), "per_seed": [round(float(x), 3) for x in vals]}


def main() -> None:
    t0 = time.time()
    splits, _ = load_maze_dataset(DATA_PATH)
    split_names = ["test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19"]

    raw: dict[str, Any] = {}
    summary: dict[str, Any] = {"seeds": SEEDS, "models": {}}

    for arch in CORE4_ARCHS:
        raw[arch] = {}
        for seed in SEEDS:
            ckpt = GRID9_ROOT / f"{arch}_d128_h4_s{seed}/checkpoint_best_val.pt"
            m = load_ckpt(ckpt)
            bench = {spn: eval_split_exact(m, splits[spn]) for spn in split_names}
            interv = eval_interventions_d50(m, splits["test_ood_d50"], n_samples=256)
            diag = eval_anchor_diagnostics_and_probes(m, splits["val_id"], splits["test_id"])
            raw[arch][str(seed)] = {"bench": bench, "interv_d50": interv, "diag_id": diag}
            print(
                f"[grid9 {arch:9s} s{seed:<3d}] id={bench['test_id']} d50={bench['test_ood_d50']} "
                f"d58={bench['test_ood_d58']} 19={bench['zeroshot_19x19']} | "
                f"blk={interv['block_c2reg']['delta_exact']} xswap4={interv['swap_xmaze_L4']['delta_exact']}({interv['swap_xmaze_L4']['flip_pct']}%) "
                f"rewind={interv['rewind_L12_from_L4']['delta_exact']} | "
                f"L16 cos={diag['L16_xmaze_cos']} tileR2={diag['L16_own_tile_count_r2']} MaxMed={diag['mean_corr_max_over_med']}",
                flush=True,
            )

        by_s = [raw[arch][str(s)] for s in SEEDS]
        summary["models"][arch] = {
            "bench": {k: agg([x["bench"][k] for x in by_s], 2) for k in split_names},
            "interv_d50": {
                "clean": agg([x["interv_d50"]["clean"] for x in by_s], 2),
                "block_c2reg": agg([x["interv_d50"]["block_c2reg"]["delta_exact"] for x in by_s], 2),
                "freeze_L0": agg([x["interv_d50"]["freeze_L0"]["delta_exact"] for x in by_s], 2),
                "freeze_L4": agg([x["interv_d50"]["freeze_L4"]["delta_exact"] for x in by_s], 2),
                "rewind_L12_from_L4": agg([x["interv_d50"]["rewind_L12_from_L4"]["delta_exact"] for x in by_s], 2),
                "swap_xmaze_L4_delta": agg([x["interv_d50"]["swap_xmaze_L4"]["delta_exact"] for x in by_s], 2),
                "swap_xmaze_L4_flip": agg([x["interv_d50"]["swap_xmaze_L4"]["flip_pct"] for x in by_s], 3),
                "swap_xmaze_L8_delta": agg([x["interv_d50"]["swap_xmaze_L8"]["delta_exact"] for x in by_s], 2),
                "swap_xmaze_L8_flip": agg([x["interv_d50"]["swap_xmaze_L8"]["flip_pct"] for x in by_s], 3),
            },
            "diag_id": {
                k: agg([x["diag_id"][k] for x in by_s], 3)
                for k in [
                    "mean_corr_max_over_med", "l16_corr_max_over_med",
                    "l8_reg_over_corr_norm", "l16_reg_over_corr_norm",
                    "L8_xmaze_cos", "L16_xmaze_cos",
                    "L8_own_tile_count_r2", "L16_own_tile_count_r2",
                    "L8_global_plen_r2", "L16_global_plen_r2",
                ]
            },
        }

    OUT_JSON.write_text(json.dumps({"summary": summary, "raw": raw}, indent=2))
    print(f"DONE in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
