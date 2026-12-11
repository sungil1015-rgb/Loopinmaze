#!/usr/bin/env python3
"""Unified 4-GPU 3-seed (s0, s42, s123) evaluation for ALL sections (1..6) of
LOOP_WALL_REGISTER_FINDINGS.md.

Workers:
  --worker bench       : Full n=4,096 Exact% + val_loss for all 66 checkpoints + sec5_3seed
  --worker probes --seed {0,42,123} : Attention geom, interventions, and all Wall Linear Probes
                         for the 8 `100k global` models + 4 `1M global` models of that seed
  --worker merge       : Combine worker outputs into outputs/analysis/md_all_3seed_summary.json
                         with exact 3-seed mean ± std and per-seed arrays.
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.config import CORE4_ARCHS, ModelConfig
from loopinmaze.data import MazeSplit, load_maze_dataset
from loopinmaze.model import LoopedMazeTransformer, build_model
from scripts.eval_register_controls_8models import (
    build_adj_wall_targets,
    fit_shared_wall_probe_gpu,
)
from scripts.eval_wall_probe_v2 import (
    build_local_global_targets,
    build_wall8_features,
    eval_logistic_probe_gpu,
    fit_logistic_probe_gpu,
    get_layer_sequence,
    ridge_multibit_acc_gpu,
    ridge_r2_gpu,
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATA_PATH = ROOT / "data/maze15_master_100k.pt"
PART_DIR = ROOT / "outputs/analysis/md_3seed_parts"
OUT_JSON = ROOT / "outputs/analysis/md_all_3seed_summary.json"
SEEDS = [0, 42, 123]


def load_ckpt(path: Path) -> LoopedMazeTransformer:
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    m = build_model(ModelConfig.from_dict(ck["model_config"])).to(DEVICE).eval()
    m.load_state_dict(ck["model"])
    return m


def sw_dir_for(arch: str, seed: int) -> Path:
    unified = ROOT / f"outputs/maze15_master_100k_static_wall/{arch}_d128_h4_s{seed}"
    if unified.exists() or seed == 42:
        return unified
    return ROOT / f"outputs/maze15_master_100k_static_wall_s{seed}/{arch}_d128_h4_s{seed}"


def read_last_val_loss(run_dir: Path) -> float | None:
    mf = run_dir / "metrics.jsonl"
    if not mf.exists():
        return None
    rows = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()]
    if not rows:
        return None
    last = rows[-1]
    if "val_id" in last and isinstance(last["val_id"], dict):
        return last["val_id"].get("loss")
    return None


@torch.no_grad()
def eval_split_exact(model: nn.Module, sp: MazeSplit, bs: int = 256) -> float:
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


def make_manhattan_dist(g: int) -> torch.Tensor:
    coords = torch.stack(torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij"), dim=-1).reshape(g * g, 2)
    return (coords[:, None, :] - coords[None, :, :]).abs().sum(-1)


@torch.no_grad()
def collect_all17_and_geom(model: nn.Module, sp: MazeSplit, n_samples: int, compute_geom: bool) -> tuple[torch.Tensor, dict[str, float]]:
    sub = sp.slice(n_samples)
    N, S = sub.tokens.shape
    D = model.cfg.dim
    g = sub.grid_size
    seq = get_layer_sequence(model)
    H_out = torch.empty((17, N, S, D), dtype=torch.float32)

    dist = make_manhattan_dist(g).to(DEVICE) if compute_geom else None
    eye_s = torch.eye(S, dtype=torch.bool, device=DEVICE) if compute_geom else None
    geom_accum = {"c2w_d3p": 0.0, "w2w_other": 0.0, "w2w_self": 0.0}

    bs = 32 if compute_geom else 64
    for st in range(0, N, bs):
        en = min(st + bs, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        B = xb.shape[0]
        is_w = (xb == 0)
        is_c = ~is_w
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = model.token_embeddings(xb)
            H_out[0, st:en] = x.float().cpu()
            for l_idx, blk in enumerate(seq, start=1):
                if compute_geom:
                    x, attn = blk(x, return_attn=True, attn_mask=None)
                    a_mean = attn.float().mean(1)  # (B, S, S)
                    for bi in range(B):
                        w = is_w[bi]
                        c = is_c[bi]
                        d3p = (dist >= 3) & w[None, :]
                        geom_accum["c2w_d3p"] += float((a_mean[bi][c] * d3p[c]).sum(-1).mean().item())
                        a_w = a_mean[bi][w]
                        geom_accum["w2w_self"] += float((a_w * eye_s[w]).sum(-1).mean().item())
                        geom_accum["w2w_other"] += float((a_w * (w[None, :] & (~eye_s))[w]).sum(-1).mean().item())
                else:
                    x = blk(x, return_attn=False, attn_mask=None)
                H_out[l_idx, st:en] = x.float().cpu()

    geom = {k: round(v / (N * 16) * 100.0, 2) for k, v in geom_accum.items()} if compute_geom else {}
    return H_out, geom


@torch.no_grad()
def collect_l8_l16(model: nn.Module, sp: MazeSplit, n_samples: int) -> dict[int, torch.Tensor]:
    sub = sp.slice(n_samples)
    N, S = sub.tokens.shape
    D = model.cfg.dim
    seq = get_layer_sequence(model)
    out = {8: torch.empty((N, S, D), dtype=torch.float32), 16: torch.empty((N, S, D), dtype=torch.float32)}
    for st in range(0, N, 64):
        en = min(st + 64, N)
        xb = sub.tokens[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = model.token_embeddings(xb)
            for l_idx, blk in enumerate(seq, start=1):
                x = blk(x, return_attn=False, attn_mask=None)
                if l_idx in out:
                    out[l_idx][st:en] = x.float().cpu()
    return out


@torch.no_grad()
def eval_interventions_id(model: nn.Module, sp: MazeSplit, n_samples: int = 256) -> dict[str, float]:
    sub = sp.slice(n_samples)
    S = sub.grid_size * sub.grid_size
    seq = get_layer_sequence(model)
    eye_m = torch.eye(S, dtype=torch.bool, device=DEVICE)
    res = {}
    for mode in ("block_w2w", "block_c2w"):
        ok = 0
        for st in range(0, n_samples, 64):
            xb = sub.tokens[st : st + 64].to(DEVICE, dtype=torch.long)
            yb = sub.targets[st : st + 64].to(DEVICE, dtype=torch.long)
            B = xb.shape[0]
            is_w = (xb == 0)
            is_c = ~is_w
            allow = torch.ones((B, S, S), dtype=torch.bool, device=DEVICE)
            if mode == "block_w2w":
                allow &= ~(is_w[:, :, None] & is_w[:, None, :] & (~eye_m[None]))
            elif mode == "block_c2w":
                allow &= ~(is_c[:, :, None] & is_w[:, None, :])
            mask = allow.unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = model.token_embeddings(xb)
                for blk in seq:
                    x = blk(x, return_attn=False, attn_mask=mask)
                preds = model.out_proj(model.norm(x)).argmax(dim=-1)
            valid = yb != -100
            ok += int(((preds == yb) | (~valid)).all(dim=-1).sum().item())
        res[mode] = round(ok / n_samples * 100.0, 2)
    return res


@torch.no_grad()
def eval_reg8_timewarp_and_cleanup_one(model_r0: nn.Module, model_r8: nn.Module, sp_d50: MazeSplit, sp_id: MazeSplit) -> dict[str, Any]:
    # Part A: Time-Warp & X-Maze Swap on ood_d50[:256] for model_r8
    sub = sp_d50.slice(256)
    N, S = sub.tokens.shape
    R = model_r8.cfg.n_registers
    seq = get_layer_sequence(model_r8)

    def run_with_reg_hook(mode: str) -> tuple[float, torch.Tensor]:
        ok = 0
        preds_all = []
        for st in range(0, N, 64):
            xb = sub.tokens[st : st + 64].to(DEVICE, dtype=torch.long)
            yb = sub.targets[st : st + 64].to(DEVICE, dtype=torch.long)
            B = xb.shape[0]
            is_w = (xb == 0)
            mask = model_r8._build_static_wall_mask(xb) if hasattr(model_r8, "_build_static_wall_mask") else None
            # Build exact static_wall mask with registers exempt
            if mask is None:
                S_tot = S + R
                allow = torch.ones((B, S_tot, S_tot), dtype=torch.bool, device=DEVICE)
                allow[:, :S, :] &= ~is_w[:, :, None]
                eye = torch.eye(S_tot, dtype=torch.bool, device=DEVICE)
                allow |= eye.unsqueeze(0)
                mask = allow.unsqueeze(1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x0 = model_r8.token_embeddings(xb)
                regs0 = model_r8.register_tokens.expand(B, -1, -1).to(x0.dtype)
                # First collect clean trajectory if needed for warp
                need_clean = mode in ("warp_L4_from_L12", "warp_L12_from_L4", "swap_xmaze_L4")
                clean_regs = {}
                if need_clean:
                    xc = torch.cat([x0, regs0], dim=1)
                    clean_regs[0] = xc[:, S:].clone()
                    for li, blk in enumerate(seq, start=1):
                        xc = blk(xc, return_attn=False, attn_mask=mask, n_registers=R)
                        # Re-pin walls for static_wall
                        xc = torch.cat([torch.where(is_w.unsqueeze(-1), x0, xc[:, :S]), xc[:, S:]], dim=1)
                        if li in (4, 12):
                            clean_regs[li] = xc[:, S:].clone()

                x = torch.cat([x0, regs0], dim=1)
                frozen = regs0.clone() if mode == "freeze_L0" else None
                for li, blk in enumerate(seq, start=1):
                    if mode == "freeze_L0":
                        x = torch.cat([x[:, :S], frozen], dim=1)
                    elif mode == "freeze_L4" and li > 4:
                        x = torch.cat([x[:, :S], frozen], dim=1)
                    elif mode == "warp_L4_from_L12" and li == 5:
                        x = torch.cat([x[:, :S], clean_regs[12]], dim=1)
                    elif mode == "warp_L12_from_L4" and li == 13:
                        x = torch.cat([x[:, :S], clean_regs[4]], dim=1)
                    elif mode == "swap_xmaze_L4" and li == 5:
                        x = torch.cat([x[:, :S], torch.roll(clean_regs[4], shifts=1, dims=0)], dim=1)

                    x = blk(x, return_attn=False, attn_mask=mask, n_registers=R)
                    x = torch.cat([torch.where(is_w.unsqueeze(-1), x0, x[:, :S]), x[:, S:]], dim=1)
                    if mode == "freeze_L4" and li == 4:
                        frozen = x[:, S:].clone()
                preds = model_r8.out_proj(model_r8.norm(x[:, :S])).argmax(dim=-1)
            valid = yb != -100
            ok += int(((preds == yb) | (~valid)).all(dim=-1).sum().item())
            preds_all.append(preds.cpu())
        return round(ok / N * 100.0, 2), torch.cat(preds_all, dim=0)

    clean_ex, clean_p = run_with_reg_hook("clean")
    valid_all = (sub.targets != -100)
    tw = {"clean": clean_ex}
    for mode in ("freeze_L0", "freeze_L4", "warp_L4_from_L12", "warp_L12_from_L4", "swap_xmaze_L4"):
        ex, pp = run_with_reg_hook(mode)
        flip = float(((pp != clean_p) & valid_all).float().sum().item() / valid_all.float().sum().item() * 100.0)
        tw[mode] = {"delta_exact": round(ex - clean_ex, 2), "flip_pct": round(flip, 3)}

    # Part B: ViT Corridor Norm Cleanup on test_id[:256] (R=0 vs R=8)
    sub_id = sp_id.slice(256)
    cleanup = {}
    for tag, m in [("r0", model_r0), ("r8", model_r8)]:
        all_mx, l16_mx, l16_p95, l16_off_on = [], [], [], []
        for st in range(0, 256, 64):
            xb = sub_id.tokens[st : st + 64].to(DEVICE, dtype=torch.long)
            yb = sub_id.targets[st : st + 64].to(DEVICE, dtype=torch.long)
            is_c = (xb != 0)
            on_p = (yb == 1) & is_c
            off_p = (yb == 0) & is_c
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                states = m(xb, return_states=True)["states"]
            for li, h in enumerate(states):
                nrm = h[:, :225].float().norm(dim=-1)
                for bi in range(xb.shape[0]):
                    cn = nrm[bi, is_c[bi]]
                    med = cn.median().item() + 1e-6
                    mx = cn.max().item() / med
                    all_mx.append(mx)
                    if li == 15:
                        l16_mx.append(mx)
                        l16_p95.append(torch.quantile(cn, 0.95).item() / med)
                        l16_off_on.append(nrm[bi, off_p[bi]].mean().item() / (nrm[bi, on_p[bi]].mean().item() + 1e-6))
        cleanup[tag] = {
            "mean_max_over_med": round(float(np.mean(all_mx)), 3),
            "l16_max_over_med": round(float(np.mean(l16_mx)), 3),
            "l16_p95_over_med": round(float(np.mean(l16_p95)), 3),
            "l16_off_over_on": round(float(np.mean(l16_off_on)), 3),
        }
    return {"timewarp_d50": tw, "cleanup_id": cleanup}


def run_worker_bench() -> None:
    t0 = time.time()
    PART_DIR.mkdir(parents=True, exist_ok=True)
    splits, _ = load_maze_dataset(DATA_PATH)
    split_names = ["test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19"]

    jobs: list[tuple[str, str, int, Path]] = []
    for seed in SEEDS:
        for arch in CORE4_ARCHS:
            jobs.append(("100k_no_wall", arch, seed, ROOT / f"outputs/maze15_master_100k_no_wall/{arch}_d128_h4_s{seed}"))
            jobs.append(("100k_static_wall", arch, seed, sw_dir_for(arch, seed)))
            jobs.append(("100k_global", arch, seed, ROOT / f"outputs/maze15_master_100k/{arch}_d128_h4_s{seed}"))
            jobs.append(("1m_global", arch, seed, ROOT / f"outputs/maze15_master_1m_global/{arch}_d128_h4_s{seed}"))
        jobs.append(("100k_regctrl", "ouro-1x16_d512", seed, ROOT / f"outputs/maze15_master_100k_regctrl/ouro-1x16_d512_h16_s{seed}"))
        jobs.append(("100k_regctrl", "ouro-2x8_d384", seed, ROOT / f"outputs/maze15_master_100k_regctrl/ouro-2x8_d384_h12_s{seed}"))
        jobs.append(("100k_regctrl", "basis2-16_d128", seed, ROOT / f"outputs/maze15_master_100k_regctrl/basis2-16_d128_h4_s{seed}"))
        jobs.append(("100k_regctrl", "deep-16_d64", seed, ROOT / f"outputs/maze15_master_100k_regctrl/deep-16_d64_h2_s{seed}"))
        jobs.append(("100k_regctrl_sw", "ouro-1x16_d512", seed, ROOT / f"outputs/maze15_master_100k_regctrl_sw/ouro-1x16_d512_h16_s{seed}"))
        jobs.append(("100k_regctrl_sw", "ouro-2x8_d384", seed, ROOT / f"outputs/maze15_master_100k_regctrl_sw/ouro-2x8_d384_h12_s{seed}"))

    bench_out: dict[str, Any] = {}
    for group, name, seed, rdir in jobs:
        m = load_ckpt(rdir / "checkpoint_best_val.pt")
        res = {spn: eval_split_exact(m, splits[spn]) for spn in split_names}
        res["val_id_loss"] = read_last_val_loss(rdir)
        bench_out.setdefault(group, {}).setdefault(name, {})[str(seed)] = res
        print(f"[bench] {group:16s} {name:14s} s{seed:<3d} -> id={res['test_id']} d50={res['test_ood_d50']} d58={res['test_ood_d58']} 19x19={res['zeroshot_19x19']}", flush=True)

    # Also run Section 5 (static_wall R=0 vs R=8 Time-Warp + ViT Norm Cleanup) for ALL 3 seeds!
    sec5_out: dict[str, Any] = {}
    for seed in SEEDS:
        for arch in CORE4_ARCHS:
            m0 = load_ckpt(sw_dir_for(arch, seed) / "checkpoint_best_val.pt")
            m8 = load_ckpt(ROOT / f"outputs/maze15_master_100k_static_wall_reg8/{arch}_d128_h4_s{seed}/checkpoint_best_val.pt")
            r5 = eval_reg8_timewarp_and_cleanup_one(m0, m8, splits["test_ood_d50"], splits["test_id"])
            sec5_out.setdefault(arch, {})[str(seed)] = r5
            print(f"[sec5 ] {arch:10s} s{seed:<3d} -> freezeL0={r5['timewarp_d50']['freeze_L0']['delta_exact']} rewind={r5['timewarp_d50']['warp_L12_from_L4']['delta_exact']} xswap_flip={r5['timewarp_d50']['swap_xmaze_L4']['flip_pct']}% | MaxMed {r5['cleanup_id']['r0']['mean_max_over_med']}->{r5['cleanup_id']['r8']['mean_max_over_med']}", flush=True)

    (PART_DIR / "bench_and_sec5.json").write_text(json.dumps({"bench": bench_out, "sec5": sec5_out}, indent=2))
    print(f"[bench+sec5] DONE in {time.time()-t0:.1f}s", flush=True)


def run_worker_probes(seed: int) -> None:
    t0 = time.time()
    PART_DIR.mkdir(parents=True, exist_ok=True)
    splits, _ = load_maze_dataset(DATA_PATH)
    n_tr, n_te = 384, 256

    tr_sp, te_id_sp, te_d58_sp, te_19_sp = splits["val_id"], splits["test_id"], splits["test_ood_d58"], splits["zeroshot_19x19"]
    tr_lg = build_local_global_targets(tr_sp, n_tr)
    te_lg = build_local_global_targets(te_id_sp, n_te)

    tr_tok, te_id_tok, te_d58_tok, te_19_tok = tr_sp.tokens[:n_tr], te_id_sp.tokens[:n_te], te_d58_sp.tokens[:n_te], te_19_sp.tokens[:n_te]
    tr_w, te_id_w = (tr_tok == 0), (te_id_tok == 0)
    tr_c, te_id_c, te_d58_c, te_19_c = (tr_tok != 0), (te_id_tok != 0), (te_d58_tok != 0), (te_19_tok != 0)

    tr_y_corr = (tr_sp.targets[:n_tr] == 1)[tr_c]
    te_id_y = (te_id_sp.targets[:n_te] == 1)[te_id_c]
    te_d58_y = (te_d58_sp.targets[:n_te] == 1)[te_d58_c]
    te_19_y = (te_19_sp.targets[:n_te] == 1)[te_19_c]

    te_id_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 225)[te_id_c]
    te_d58_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 225)[te_d58_c]
    te_19_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 361)[te_19_c]

    tr_adj_m, tr_adj_y = build_adj_wall_targets(tr_sp, n_tr)
    te_adj_m, te_adj_y = build_adj_wall_targets(te_id_sp, n_te)
    tr_adj_mt = torch.from_numpy(tr_adj_m)
    te_adj_mt = torch.from_numpy(te_adj_m)
    tr_adj_yt = torch.from_numpy(tr_adj_y[tr_adj_m]).float()
    te_adj_yt = torch.from_numpy(te_adj_y[te_adj_m]).float()
    te_adj_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 225)[te_adj_mt]

    roster_100k = [
        ("ouro-1x16_d128", ROOT / f"outputs/maze15_master_100k/ouro-1x16_d128_h4_s{seed}/checkpoint_best_val.pt"),
        ("ouro-2x8_d128",  ROOT / f"outputs/maze15_master_100k/ouro-2x8_d128_h4_s{seed}/checkpoint_best_val.pt"),
        ("ouro-4x4_d128",  ROOT / f"outputs/maze15_master_100k/ouro-4x4_d128_h4_s{seed}/checkpoint_best_val.pt"),
        ("ouro-1x16_d512", ROOT / f"outputs/maze15_master_100k_regctrl/ouro-1x16_d512_h16_s{seed}/checkpoint_best_val.pt"),
        ("ouro-2x8_d384",  ROOT / f"outputs/maze15_master_100k_regctrl/ouro-2x8_d384_h12_s{seed}/checkpoint_best_val.pt"),
        ("basis2-16_d128", ROOT / f"outputs/maze15_master_100k_regctrl/basis2-16_d128_h4_s{seed}/checkpoint_best_val.pt"),
        ("deep-16_d64",    ROOT / f"outputs/maze15_master_100k_regctrl/deep-16_d64_h2_s{seed}/checkpoint_best_val.pt"),
        ("deep-16_d128",   ROOT / f"outputs/maze15_master_100k/deep-16_d128_h4_s{seed}/checkpoint_best_val.pt"),
    ]
    roster_1m = [
        (f"{arch}_d128", ROOT / f"outputs/maze15_master_1m_global/{arch}_d128_h4_s{seed}/checkpoint_best_val.pt")
        for arch in CORE4_ARCHS
    ]

    def eval_one_model(ckpt_path: Path, full_shared: bool) -> dict[str, Any]:
        m = load_ckpt(ckpt_path)
        H_tr, _ = collect_all17_and_geom(m, tr_sp, n_tr, compute_geom=False)
        H_id, geom = collect_all17_and_geom(m, te_id_sp, n_te, compute_geom=True)
        H_d58 = collect_l8_l16(m, te_d58_sp, n_te)
        H_19 = collect_l8_l16(m, te_19_sp, n_te)
        interv = eval_interventions_id(m, te_id_sp, n_samples=256)

        # SharedWall (L1..L16 single head)
        shared_l8, shared_l16 = None, None
        if full_shared:
            sf = fit_shared_wall_probe_gpu(H_tr, tr_adj_m, tr_adj_y, H_id, te_adj_m, te_adj_y)
            shared_l8, shared_l16 = sf[7], sf[15]

        # 1-Wall adj_on_path at L8, L16
        w1 = {}
        for l in (8, 16):
            lin, mu, sd = fit_logistic_probe_gpu(H_tr[l][tr_adj_mt], tr_adj_yt)
            w1[f"L{l}_f1"] = eval_logistic_probe_gpu(lin, mu, sd, H_id[l][te_adj_mt], te_adj_yt, te_adj_mids, n_te)["f1"]

        # Local-vs-Global (L8, L16)
        lg = {}
        for l in (8, 16):
            Xw_tr, Xw_te = H_tr[l][tr_w], H_id[l][te_id_w]
            Xc_tr, Xc_te = H_tr[l][tr_c], H_id[l][te_id_c]
            lg[f"L{l}"] = {
                "wall_pos_r2": ridge_r2_gpu(Xw_tr, tr_lg["pos_rc"][tr_w], Xw_te, te_lg["pos_rc"][te_id_w]),
                "wall_nb4_acc": ridge_multibit_acc_gpu(Xw_tr, tr_lg["local_nb4"][tr_w], Xw_te, te_lg["local_nb4"][te_id_w]),
                "wall_plen_r2": ridge_r2_gpu(Xw_tr, tr_lg["path_len"][tr_w], Xw_te, te_lg["path_len"][te_id_w]),
                "corr_plen_r2": ridge_r2_gpu(Xc_tr, tr_lg["path_len"][tr_c], Xc_te, te_lg["path_len"][te_id_c]),
            }

        # Corridor(D), Wall8-MeanPool(D), Wall8-Concat(8D) at L8, L16 across ID / d58 / 19x19
        w2c = {}
        for l in (8, 16):
            w2c[f"L{l}"] = {}
            for fn in ("corr_D", "wall8_mean_D", "wall8_concat_8D"):
                if fn == "corr_D":
                    F_tr, F_id, F_d58, F_19 = H_tr[l][tr_c], H_id[l][te_id_c], H_d58[l][te_d58_c], H_19[l][te_19_c]
                else:
                    mode = "meanpool" if fn == "wall8_mean_D" else "concat"
                    F_tr = build_wall8_features(H_tr[l], tr_tok, 15, mode)[tr_c]
                    F_id = build_wall8_features(H_id[l], te_id_tok, 15, mode)[te_id_c]
                    F_d58 = build_wall8_features(H_d58[l], te_d58_tok, 15, mode)[te_d58_c]
                    F_19 = build_wall8_features(H_19[l], te_19_tok, 19, mode)[te_19_c]
                lin, mu, sd = fit_logistic_probe_gpu(F_tr, tr_y_corr)
                w2c[f"L{l}"][fn] = {
                    "test_id": eval_logistic_probe_gpu(lin, mu, sd, F_id, te_id_y, te_id_mids, n_te),
                    "test_ood_d58": eval_logistic_probe_gpu(lin, mu, sd, F_d58, te_d58_y, te_d58_mids, n_te),
                    "zeroshot_19x19": eval_logistic_probe_gpu(lin, mu, sd, F_19, te_19_y, te_19_mids, n_te),
                }

        return {
            "attn_geom": geom,
            "interventions_id": interv,
            "shared_wall_L8": shared_l8,
            "shared_wall_L16": shared_l16,
            "wall1_adj": w1,
            "local_global": lg,
            "wall2corr": w2c,
        }

    out = {"seed": seed, "100k_global": {}, "1m_global": {}}
    for name, p in roster_100k:
        r = eval_one_model(p, full_shared=True)
        out["100k_global"][name] = r
        print(f"[probes s{seed:<3d}] 100k {name:14s}: L8_plen={r['local_global']['L8']['wall_plen_r2']:.3f} L8_pos={r['local_global']['L8']['wall_pos_r2']:.3f} SharedL8={r['shared_wall_L8']} MeanL8_19={r['wall2corr']['L8']['wall8_mean_D']['zeroshot_19x19']['f1']} CatL16_Ex={r['wall2corr']['L16']['wall8_concat_8D']['test_id']['exact']}", flush=True)
    for name, p in roster_1m:
        r = eval_one_model(p, full_shared=False)
        out["1m_global"][name] = r
        print(f"[probes s{seed:<3d}]  1M  {name:14s}: L8_plen={r['local_global']['L8']['wall_plen_r2']:.3f} L8_pos={r['local_global']['L8']['wall_pos_r2']:.3f} MeanL8_id={r['wall2corr']['L8']['wall8_mean_D']['test_id']['f1']} MeanL8_19={r['wall2corr']['L8']['wall8_mean_D']['zeroshot_19x19']['f1']}", flush=True)

    (PART_DIR / f"probes_s{seed}.json").write_text(json.dumps(out, indent=2))
    print(f"[probes s{seed}] DONE in {time.time()-t0:.1f}s", flush=True)


def agg_list(vals: list[float]) -> dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=0)), 2),
        "per_seed": [round(float(x), 3) for x in vals],
    }


def agg_r2(vals: list[float]) -> dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 3),
        "std": round(float(arr.std(ddof=0)), 3),
        "per_seed": [round(float(x), 3) for x in vals],
    }


def run_merge() -> None:
    b5 = json.loads((PART_DIR / "bench_and_sec5.json").read_text())
    ps = {s: json.loads((PART_DIR / f"probes_s{s}.json").read_text()) for s in SEEDS}

    merged: dict[str, Any] = {"seeds": SEEDS, "bench": {}, "probes_100k": {}, "probes_1m": {}, "sec5": {}}

    # Merge benchmarks
    for grp, models in b5["bench"].items():
        merged["bench"][grp] = {}
        for mname, by_s in models.items():
            merged["bench"][grp][mname] = {
                k: agg_list([by_s[str(s)][k] for s in SEEDS])
                for k in ["test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19"]
            }
            vls = [by_s[str(s)]["val_id_loss"] for s in SEEDS if by_s[str(s)]["val_id_loss"] is not None]
            if vls:
                merged["bench"][grp][mname]["val_id_loss"] = {
                    "mean": round(float(np.mean(vls)), 5),
                    "per_seed": vls,
                }

    # Merge 100k & 1M probes
    for tag, dst in [("100k_global", "probes_100k"), ("1m_global", "probes_1m")]:
        mnames = list(ps[42][tag].keys())
        for mname in mnames:
            d0, d42, d123 = [ps[s][tag][mname] for s in SEEDS]
            row: dict[str, Any] = {
                "c2w_d3p": agg_list([d["attn_geom"]["c2w_d3p"] for d in (d0, d42, d123)]),
                "w2w_other": agg_list([d["attn_geom"]["w2w_other"] for d in (d0, d42, d123)]),
                "w2w_self": agg_list([d["attn_geom"]["w2w_self"] for d in (d0, d42, d123)]),
                "block_w2w": agg_list([d["interventions_id"]["block_w2w"] for d in (d0, d42, d123)]),
                "block_c2w": agg_list([d["interventions_id"]["block_c2w"] for d in (d0, d42, d123)]),
                "wall1_L8_f1": agg_list([d["wall1_adj"]["L8_f1"] for d in (d0, d42, d123)]),
                "wall1_L16_f1": agg_list([d["wall1_adj"]["L16_f1"] for d in (d0, d42, d123)]),
                "L8_wall_pos_r2": agg_r2([d["local_global"]["L8"]["wall_pos_r2"] for d in (d0, d42, d123)]),
                "L8_wall_nb4_acc": agg_list([d["local_global"]["L8"]["wall_nb4_acc"] for d in (d0, d42, d123)]),
                "L8_wall_plen_r2": agg_r2([d["local_global"]["L8"]["wall_plen_r2"] for d in (d0, d42, d123)]),
                "L8_corr_plen_r2": agg_r2([d["local_global"]["L8"]["corr_plen_r2"] for d in (d0, d42, d123)]),
                "L16_wall_plen_r2": agg_r2([d["local_global"]["L16"]["wall_plen_r2"] for d in (d0, d42, d123)]),
                "L8_corr_D_id_f1": agg_list([d["wall2corr"]["L8"]["corr_D"]["test_id"]["f1"] for d in (d0, d42, d123)]),
                "L8_mean_D_id_f1": agg_list([d["wall2corr"]["L8"]["wall8_mean_D"]["test_id"]["f1"] for d in (d0, d42, d123)]),
                "L8_mean_D_d58_f1": agg_list([d["wall2corr"]["L8"]["wall8_mean_D"]["test_ood_d58"]["f1"] for d in (d0, d42, d123)]),
                "L8_mean_D_19_f1": agg_list([d["wall2corr"]["L8"]["wall8_mean_D"]["zeroshot_19x19"]["f1"] for d in (d0, d42, d123)]),
                "L8_concat_id_f1": agg_list([d["wall2corr"]["L8"]["wall8_concat_8D"]["test_id"]["f1"] for d in (d0, d42, d123)]),
                "L16_concat_id_f1": agg_list([d["wall2corr"]["L16"]["wall8_concat_8D"]["test_id"]["f1"] for d in (d0, d42, d123)]),
                "L16_concat_id_ex": agg_list([d["wall2corr"]["L16"]["wall8_concat_8D"]["test_id"]["exact"] for d in (d0, d42, d123)]),
                "L16_concat_19_f1": agg_list([d["wall2corr"]["L16"]["wall8_concat_8D"]["zeroshot_19x19"]["f1"] for d in (d0, d42, d123)]),
                "L16_concat_19_ex": agg_list([d["wall2corr"]["L16"]["wall8_concat_8D"]["zeroshot_19x19"]["exact"] for d in (d0, d42, d123)]),
            }
            if d42["shared_wall_L8"] is not None:
                row["shared_wall_L8"] = agg_list([d["shared_wall_L8"] for d in (d0, d42, d123)])
                row["shared_wall_L16"] = agg_list([d["shared_wall_L16"] for d in (d0, d42, d123)])
            merged[dst][mname] = row

    # Merge Section 5
    for arch in CORE4_ARCHS:
        by_s = b5["sec5"][arch]
        merged["sec5"][arch] = {
            "clean_d50": agg_list([by_s[str(s)]["timewarp_d50"]["clean"] for s in SEEDS]),
            "freeze_L0": agg_list([by_s[str(s)]["timewarp_d50"]["freeze_L0"]["delta_exact"] for s in SEEDS]),
            "freeze_L4": agg_list([by_s[str(s)]["timewarp_d50"]["freeze_L4"]["delta_exact"] for s in SEEDS]),
            "warp_L4_from_L12": agg_list([by_s[str(s)]["timewarp_d50"]["warp_L4_from_L12"]["delta_exact"] for s in SEEDS]),
            "warp_L12_from_L4": agg_list([by_s[str(s)]["timewarp_d50"]["warp_L12_from_L4"]["delta_exact"] for s in SEEDS]),
            "xswap_L4_flip": agg_list([by_s[str(s)]["timewarp_d50"]["swap_xmaze_L4"]["flip_pct"] for s in SEEDS]),
            "r0_mean_max_med": agg_list([by_s[str(s)]["cleanup_id"]["r0"]["mean_max_over_med"] for s in SEEDS]),
            "r8_mean_max_med": agg_list([by_s[str(s)]["cleanup_id"]["r8"]["mean_max_over_med"] for s in SEEDS]),
            "r0_l16_max_med": agg_list([by_s[str(s)]["cleanup_id"]["r0"]["l16_max_over_med"] for s in SEEDS]),
            "r8_l16_max_med": agg_list([by_s[str(s)]["cleanup_id"]["r8"]["l16_max_over_med"] for s in SEEDS]),
        }

    OUT_JSON.write_text(json.dumps(merged, indent=2))
    print(f"MERGED 3-SEED SUMMARY SAVED -> {OUT_JSON}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["bench", "probes", "merge"], required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.worker == "bench":
        run_worker_bench()
    elif args.worker == "probes":
        run_worker_probes(args.seed)
    elif args.worker == "merge":
        run_merge()


if __name__ == "__main__":
    main()
