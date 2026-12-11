#!/usr/bin/env python3
"""Full 3-seed comparison: wall_loss_target=0 vs baseline wall_loss_target=-100 (Core-4 d128, 100k).

Evaluates:
  1. Full n=4,096 Exact% (test_id, ood_d50, ood_d58, zeroshot_19x19) + Wall pred==0 Acc%
  2. Role geometry: E_out (Corr vs Wall) at L16 on test_id & ood_d58, cos(L8, L16), W/C norm ratio
  3. Wall content probes:
       - L8/L16 Border d* R2, L4/L8 min(dS,dG) R2, L8/L16 Slack R2, L16 4-Dir On-Path F1
       - L8->L16 Wall Transfer F1 (RMSNorm)
       - L16 Wall8-Concat(8D) -> Corridor Exact% (test_id & 19x19) & Wall8-MeanPool(D) 19x19 F1
  4. Causal wall interventions on ood_d58[:512] (corridors 100% untouched):
       - Freeze @L4, @L8
       - Mean-Ablate @L8
       - Local Delta Steering @L8: off+2D vs rand, single-component locality (Comp vs Other)
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.config import CORE4_ARCHS
from loopinmaze.data import MazeSplit, load_maze_dataset
from scripts.eval_2d_dual_state_proofs import (
    DEVICE,
    build_local_wall_masks,
    eval_proof1_one,
    eval_proof2_one,
    eval_split_preds,
    load_ckpt,
)
from scripts.eval_register_controls_8models import build_adj_wall_targets
from scripts.eval_wall_probe_v2 import (
    build_wall8_features,
    eval_logistic_probe_gpu,
    fit_logistic_probe_gpu,
)

DATA_PATH = ROOT / "data/maze15_master_100k.pt"
OUT_JSON = ROOT / "outputs/analysis/wall_t0_3seed_comparison.json"
SEEDS = [0, 42, 123]


def bfs_dist(is_corr: np.ndarray, sr: int, sc: int) -> np.ndarray:
    g = is_corr.shape[0]
    dist = np.full((g, g), -1, dtype=np.int32)
    dist[sr, sc] = 0
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        d = dist[r, c] + 1
        if r > 0 and is_corr[r - 1, c] and dist[r - 1, c] == -1: dist[r - 1, c] = d; q.append((r - 1, c))
        if r + 1 < g and is_corr[r + 1, c] and dist[r + 1, c] == -1: dist[r + 1, c] = d; q.append((r + 1, c))
        if c > 0 and is_corr[r, c - 1] and dist[r, c - 1] == -1: dist[r, c - 1] = d; q.append((r, c - 1))
        if c + 1 < g and is_corr[r, c + 1] and dist[r, c + 1] == -1: dist[r, c + 1] = d; q.append((r, c + 1))
    return dist


def build_bfs_targets(sp: MazeSplit) -> dict[str, torch.Tensor]:
    N, S = sp.tokens.shape
    g = sp.grid_size
    tok = sp.tokens.view(N, g, g).numpy()
    tgt = sp.targets.view(N, g, g).numpy()
    path_len = np.zeros((N, g, g, 1), dtype=np.float32)
    dist_min = np.zeros((N, g, g, 1), dtype=np.float32)
    slack = np.zeros((N, g, g, 1), dtype=np.float32)
    nb4_on = np.zeros((N, g, g, 4), dtype=np.float32)
    w_adj = np.zeros((N, g, g), dtype=bool)
    w_border = np.zeros((N, g, g), dtype=bool)
    rr, cc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for i in range(N):
        t, y = tok[i], tgt[i]
        is_c = (t != 0)
        is_w = ~is_c
        sr, sc = map(int, np.argwhere(t == 2)[0])
        gr, gc = map(int, np.argwhere(t == 3)[0])
        dS = bfs_dist(is_c, sr, sc)
        dG = bfs_dist(is_c, gr, gc)
        ds = float(dS[gr, gc])
        path_len[i, :, :, 0] = ds
        w_border[i] = is_w & ((rr == 0) | (rr == g - 1) | (cc == 0) | (cc == g - 1))
        for r in range(g):
            for c in range(g):
                if not is_w[r, c]:
                    continue
                n_dS, n_dG, n_sl = [], [], []
                for di, (dr, dc) in enumerate(dirs):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < g and 0 <= nc < g and is_c[nr, nc]:
                        if y[nr, nc] == 1:
                            nb4_on[i, r, c, di] = 1.0
                        if dS[nr, nc] >= 0 and dG[nr, nc] >= 0:
                            n_dS.append(dS[nr, nc])
                            n_dG.append(dG[nr, nc])
                            n_sl.append(dS[nr, nc] + dG[nr, nc] - ds)
                if n_dS:
                    w_adj[i, r, c] = True
                    dist_min[i, r, c, 0] = min(min(n_dS), min(n_dG))
                    slack[i, r, c, 0] = min(n_sl)
    return {
        "w_adj": torch.from_numpy(w_adj.reshape(N, S)),
        "w_border": torch.from_numpy(w_border.reshape(N, S)),
        "path_len": torch.from_numpy(path_len.reshape(N, S, 1)),
        "dist_min": torch.from_numpy(dist_min.reshape(N, S, 1)),
        "slack": torch.from_numpy(slack.reshape(N, S, 1)),
        "nb4_on": torch.from_numpy(nb4_on.reshape(N, S, 4)),
    }


def ridge_gpu(Xtr: torch.Tensor, Ytr: torch.Tensor, Xte: torch.Tensor, Yte: torch.Tensor, mode: str = "r2") -> float:
    Xtr = Xtr.to(DEVICE).float(); Ytr = Ytr.to(DEVICE).float()
    Xte = Xte.to(DEVICE).float(); Yte = Yte.to(DEVICE).float()
    mu = Xtr.mean(0, keepdim=True)
    sd = Xtr.std(0, keepdim=True).clamp_min(1e-5)
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    A = torch.cat([Xtr, torch.ones((Xtr.shape[0], 1), device=DEVICE)], dim=1)
    B = torch.cat([Xte, torch.ones((Xte.shape[0], 1), device=DEVICE)], dim=1)
    reg = torch.eye(A.shape[1], device=DEVICE) * 10.0
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(A.T @ A + reg, A.T @ Ytr)
    pred = B @ W
    if mode == "r2":
        ss_res = ((Yte - pred) ** 2).sum(0)
        ss_tot = ((Yte - Yte.mean(0, keepdim=True)) ** 2).sum(0).clamp_min(1e-8)
        return round(float((1.0 - ss_res / ss_tot).mean().item()), 3)
    p = pred > 0.5; y = Yte > 0.5
    tp = (p & y).sum().float(); fp = (p & ~y).sum().float(); fn = (~p & y).sum().float()
    return round(float((2 * tp / (2 * tp + fp + fn).clamp_min(1.0)).item() * 100.0), 2)


@torch.no_grad()
def collect_states(m: torch.nn.Module, sp: MazeSplit, layers=(4, 8, 16), norm_layers=(8, 16)) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    N, S = sp.tokens.shape
    D = m.cfg.dim
    raw = {l: torch.empty((N, S, D), dtype=torch.float32) for l in layers}
    nrm = {l: torch.empty((N, S, D), dtype=torch.float32) for l in norm_layers}
    for st in range(0, N, 128):
        en = min(st + 128, N)
        xb = sp.tokens[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sts = m(xb, return_states=True)["states"]
            for l in layers:
                raw[l][st:en] = sts[l - 1].float().cpu()
            for l in norm_layers:
                nrm[l][st:en] = m.norm(sts[l - 1]).float().cpu()
    return raw, nrm


@torch.no_grad()
def wall_pred0_acc(m: torch.nn.Module, sp: MazeSplit) -> tuple[float, float]:
    sub = sp.slice(256)
    xb = sub.tokens.to(DEVICE, dtype=torch.long)
    is_w = (xb == 0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lg = m(xb).float()
    acc0 = float((lg.argmax(-1)[is_w] == 0).float().mean().item() * 100.0)
    mean_diff = float((lg[..., 1] - lg[..., 0])[is_w].mean().item())
    return round(acc0, 2), round(mean_diff, 2)


def agg(vals: list[float], dec: int = 2) -> dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), dec), "std": round(float(arr.std(ddof=0)), dec), "per_seed": [round(float(x), dec) for x in vals]}


def main() -> None:
    t0 = time.time()
    splits, _ = load_maze_dataset(DATA_PATH)
    tr_sp = splits["val_id"].slice(384)
    te_id = splits["test_id"].slice(256)
    te_19 = splits["zeroshot_19x19"].slice(256)
    masks_d58 = build_local_wall_masks(splits["test_ood_d58"].tokens[:512], splits["test_ood_d58"].targets[:512], 15)

    tr_bfs = build_bfs_targets(tr_sp)
    te_bfs = build_bfs_targets(te_id)

    tr_adj_m, tr_adj_y = build_adj_wall_targets(tr_sp, 384)
    te_adj_m, te_adj_y = build_adj_wall_targets(te_id, 256)
    tr_am = torch.from_numpy(tr_adj_m); te_am = torch.from_numpy(te_adj_m)
    tr_ay = torch.from_numpy(tr_adj_y[tr_adj_m]).float()
    te_ay = torch.from_numpy(te_adj_y[te_adj_m]).float()
    te_amids = torch.arange(256).unsqueeze(1).expand(256, 225)[te_am]

    tr_c = (tr_sp.tokens != 0); te_c = (te_id.tokens != 0); te19_c = (te_19.tokens != 0)
    tr_yc = (tr_sp.targets == 1)[tr_c].float()
    te_yc = (te_id.targets == 1)[te_c].float()
    te19_yc = (te_19.targets == 1)[te19_c].float()
    te_cmids = torch.arange(256).unsqueeze(1).expand(256, 225)[te_c]
    te19_cmids = torch.arange(256).unsqueeze(1).expand(256, 361)[te19_c]

    raw_res: dict[str, dict[str, dict[str, Any]]] = {"wall_t0": {}, "baseline": {}}

    for cond, base_dir in [
        ("wall_t0", ROOT / "outputs/maze15_master_100k_wall_t0"),
        ("baseline", ROOT / "outputs/maze15_master_100k"),
    ]:
        for arch in CORE4_ARCHS:
            raw_res[cond][arch] = {}
            for s in SEEDS:
                ck_path = base_dir / f"{arch}_d128_h4_s{s}/checkpoint_best_val.pt"
                m = load_ckpt(ck_path)

                # 1. Full n=4096 benchmark + wall pred==0 acc
                bench = {}
                for spn in ("test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19"):
                    ex, _, _ = eval_split_preds(m, splits[spn])
                    bench[spn] = ex
                w_acc0, w_ldiff = wall_pred0_acc(m, splits["test_id"])

                # 2. Proof 1 geometry (test_id & ood_d58)
                p1_id = eval_proof1_one(m, splits["test_id"], n_samples=256, compute_attn_flow=False)
                p1_58 = eval_proof1_one(m, splits["test_ood_d58"], n_samples=256, compute_attn_flow=False)

                # 3. Algorithmic & Wall-to-Corr probes
                Htr_r, Htr_n = collect_states(m, tr_sp)
                Hid_r, Hid_n = collect_states(m, te_id)
                H19_r, _ = collect_states(m, te_19, layers=(16,), norm_layers=())

                probes = {
                    "L8_border_dstar": ridge_gpu(Htr_r[8][tr_bfs["w_border"]], tr_bfs["path_len"][tr_bfs["w_border"]], Hid_r[8][te_bfs["w_border"]], te_bfs["path_len"][te_bfs["w_border"]], "r2"),
                    "L16_border_dstar": ridge_gpu(Htr_r[16][tr_bfs["w_border"]], tr_bfs["path_len"][tr_bfs["w_border"]], Hid_r[16][te_bfs["w_border"]], te_bfs["path_len"][te_bfs["w_border"]], "r2"),
                    "L4_min_dSdG": ridge_gpu(Htr_r[4][tr_bfs["w_adj"]], tr_bfs["dist_min"][tr_bfs["w_adj"]], Hid_r[4][te_bfs["w_adj"]], te_bfs["dist_min"][te_bfs["w_adj"]], "r2"),
                    "L8_min_dSdG": ridge_gpu(Htr_r[8][tr_bfs["w_adj"]], tr_bfs["dist_min"][tr_bfs["w_adj"]], Hid_r[8][te_bfs["w_adj"]], te_bfs["dist_min"][te_bfs["w_adj"]], "r2"),
                    "L8_slack": ridge_gpu(Htr_r[8][tr_bfs["w_adj"]], tr_bfs["slack"][tr_bfs["w_adj"]], Hid_r[8][te_bfs["w_adj"]], te_bfs["slack"][te_bfs["w_adj"]], "r2"),
                    "L16_4dir_f1": ridge_gpu(Htr_r[16][tr_bfs["w_adj"]], tr_bfs["nb4_on"][tr_bfs["w_adj"]], Hid_r[16][te_bfs["w_adj"]], te_bfs["nb4_on"][te_bfs["w_adj"]], "f1"),
                }

                # L8 -> L16 Wall Transfer F1 (RMSNorm)
                lin8, mu8, sd8 = fit_logistic_probe_gpu(Htr_n[8][tr_am], tr_ay)
                lin16, mu16, sd16 = fit_logistic_probe_gpu(Htr_n[16][tr_am], tr_ay)
                probes["L8_wall_f1"] = eval_logistic_probe_gpu(lin8, mu8, sd8, Hid_n[8][te_am], te_ay, te_amids, 256)["f1"]
                probes["L16_wall_f1"] = eval_logistic_probe_gpu(lin16, mu16, sd16, Hid_n[16][te_am], te_ay, te_amids, 256)["f1"]
                probes["L8_to_L16_transfer_f1"] = eval_logistic_probe_gpu(lin8, mu8, sd8, Hid_n[16][te_am], te_ay, te_amids, 256)["f1"]

                # L16 Wall8-Concat(8D) Exact% & Wall8-MeanPool(D) 19x19 F1
                Fc_tr = build_wall8_features(Htr_r[16], tr_sp.tokens, 15, "concat")[tr_c]
                Fc_id = build_wall8_features(Hid_r[16], te_id.tokens, 15, "concat")[te_c]
                Fc_19 = build_wall8_features(H19_r[16], te_19.tokens, 19, "concat")[te19_c]
                linc, muc, sdc = fit_logistic_probe_gpu(Fc_tr, tr_yc)
                probes["L16_wall8_cat_id_ex"] = eval_logistic_probe_gpu(linc, muc, sdc, Fc_id, te_yc, te_cmids, 256)["exact"]
                probes["L16_wall8_cat_19_ex"] = eval_logistic_probe_gpu(linc, muc, sdc, Fc_19, te19_yc, te19_cmids, 256)["exact"]

                Fm_tr = build_wall8_features(Htr_r[16], tr_sp.tokens, 15, "meanpool")[tr_c]
                Fm_19 = build_wall8_features(H19_r[16], te_19.tokens, 19, "meanpool")[te19_c]
                linm, mum, sdm = fit_logistic_probe_gpu(Fm_tr, tr_yc)
                probes["L16_wall8_mean_19_f1"] = eval_logistic_probe_gpu(linm, mum, sdm, Fm_19, te19_yc, te19_cmids, 256)["f1"]

                # 4. Proof 2 causal wall interventions on ood_d58[:512]
                p2 = eval_proof2_one(m, splits["test_ood_d58"], n_samples=512, local_masks=masks_d58, seed_rng=s)

                raw_res[cond][arch][str(s)] = {
                    "bench": bench,
                    "wall_pred0_acc": w_acc0,
                    "wall_mean_logit_diff": w_ldiff,
                    "geom": {
                        "id_Eout_C16": p1_id["E_out1_corr_pct"][15],
                        "id_Eout_W16": p1_id["E_out1_wall_pct"][15],
                        "d58_Eout_C16": p1_58["E_out1_corr_pct"][15],
                        "d58_Eout_W16": p1_58["E_out1_wall_pct"][15],
                        "d58_cos816_C": p1_58["conveyor"]["cos_L8_L16_corr"],
                        "d58_cos816_W": p1_58["conveyor"]["cos_L8_L16_wall"],
                        "id_W_over_C_norm16": p1_id["wall_over_corr_norm"][15],
                    },
                    "probes": probes,
                    "causal_d58": {
                        "clean": p2["clean_exact"],
                        "freeze_L4": p2["freeze_curve"]["L4"]["exact"],
                        "freeze_L8": p2["freeze_curve"]["L8"]["exact"],
                        "mean_ablate_L8_dEx": p2["timewarp_and_swap"]["mean_ablate_L8"]["delta_exact"],
                        "L8_off_plus2D_0to1": p2["local_steering"]["L8"]["off_plus_delta"]["off_adj_flip_0to1_pct"],
                        "L8_off_rand_0to1": p2["local_steering"]["L8"]["off_plus_rand"]["off_adj_flip_0to1_pct"],
                        "L8_comp_0to1": p2["local_steering"]["L8"]["comp_plus_delta"]["comp_flip_0to1_pct"],
                        "L8_other_0to1": p2["local_steering"]["L8"]["comp_plus_delta"]["other_flip_0to1_pct"],
                    },
                }
                print(
                    f"[{cond:8s}] {arch:9s} s{s:<3d} | d58={bench['test_ood_d58']:5.1f} 19x19={bench['zeroshot_19x19']:5.1f} w0={w_acc0:5.1f}% | "
                    f"EoutW(id/58)={p1_id['E_out1_wall_pct'][15]:4.1f}/{p1_58['E_out1_wall_pct'][15]:4.1f}% | "
                    f"L8d*={probes['L8_border_dstar']:.2f} xfer={probes['L8_to_L16_transfer_f1']:4.1f}% catEx={probes['L16_wall8_cat_id_ex']:4.1f}% | "
                    f"mAb8={p2['timewarp_and_swap']['mean_ablate_L8']['delta_exact']:+5.1f} off2D={p2['local_steering']['L8']['off_plus_delta']['off_adj_flip_0to1_pct']:.2f}%",
                    flush=True,
                )
                del m
                torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± std
    summary: dict[str, Any] = {"seeds": SEEDS, "wall_t0": {}, "baseline": {}}
    for cond in ("wall_t0", "baseline"):
        for arch in CORE4_ARCHS:
            rows = [raw_res[cond][arch][str(s)] for s in SEEDS]
            summary[cond][arch] = {
                "bench": {k: agg([r["bench"][k] for r in rows], 2) for k in ("test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19")},
                "wall_pred0_acc": agg([r["wall_pred0_acc"] for r in rows], 2),
                "wall_mean_logit_diff": agg([r["wall_mean_logit_diff"] for r in rows], 2),
                "geom": {k: agg([r["geom"][k] for r in rows], 3) for k in rows[0]["geom"].keys()},
                "probes": {k: agg([r["probes"][k] for r in rows], 3) for k in rows[0]["probes"].keys()},
                "causal_d58": {k: agg([r["causal_d58"][k] for r in rows], 2) for k in rows[0]["causal_d58"].keys()},
            }

    OUT_JSON.write_text(json.dumps({"summary": summary, "raw": raw_res}, indent=2))
    print(f"\nSAVED -> {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)

    # Print side-by-side summary tables
    print("\n================ TABLE 1: Performance (n=4,096, 3-seed mean±std) ================")
    print(f"{'Arch':10s} | {'Cond':8s} | {'w==0%':6s} | {'test_id':11s} | {'ood_d50':11s} | {'ood_d58':11s} | {'19x19':11s}")
    for arch in CORE4_ARCHS:
        for cond in ("baseline", "wall_t0"):
            r = summary[cond][arch]
            b = r["bench"]
            print(f"{arch:10s} | {cond:8s} | {r['wall_pred0_acc']['mean']:5.1f}% | "
                  f"{b['test_id']['mean']:5.1f}±{b['test_id']['std']:4.1f} | "
                  f"{b['test_ood_d50']['mean']:5.1f}±{b['test_ood_d50']['std']:4.1f} | "
                  f"{b['test_ood_d58']['mean']:5.1f}±{b['test_ood_d58']['std']:4.1f} | "
                  f"{b['zeroshot_19x19']['mean']:5.1f}±{b['zeroshot_19x19']['std']:4.1f}")

    print("\n================ TABLE 2: Geometry & Wall Content (3-seed mean) ================")
    print(f"{'Arch':10s} | {'Cond':8s} | {'EoutW id/58':11s} | {'cosW(8,16)':10s} | {'L8 Brd d*':9s} | {'L8 minD':7s} | {'L8->16 F1':9s} | {'Cat16 Ex':8s} | {'Mn16 19':7s}")
    for arch in CORE4_ARCHS:
        for cond in ("baseline", "wall_t0"):
            g = summary[cond][arch]["geom"]
            p = summary[cond][arch]["probes"]
            print(f"{arch:10s} | {cond:8s} | {g['id_Eout_W16']['mean']:4.1f}/{g['d58_Eout_W16']['mean']:4.1f}% | "
                  f"{g['d58_cos816_W']['mean']:10.3f} | {p['L8_border_dstar']['mean']:9.3f} | {p['L8_min_dSdG']['mean']:7.3f} | "
                  f"{p['L8_to_L16_transfer_f1']['mean']:8.1f}% | {p['L16_wall8_cat_id_ex']['mean']:7.1f}% | {p['L16_wall8_mean_19_f1']['mean']:6.1f}%")

    print("\n================ TABLE 3: Causal Interventions on ood_d58[:512] (3-seed mean) ================")
    print(f"{'Arch':10s} | {'Cond':8s} | {'MeanAbL8 Δ':10s} | {'FrzL4 Ex':8s} | {'FrzL8 Ex':8s} | {'L8 off+2D':9s} | {'Rand':6s} | {'Comp/Other':12s}")
    for arch in CORE4_ARCHS:
        for cond in ("baseline", "wall_t0"):
            c = summary[cond][arch]["causal_d58"]
            print(f"{arch:10s} | {cond:8s} | {c['mean_ablate_L8_dEx']['mean']:+9.1f} | "
                  f"{c['freeze_L4']['mean']:7.1f}% | {c['freeze_L8']['mean']:7.1f}% | "
                  f"{c['L8_off_plus2D_0to1']['mean']:8.2f}% | {c['L8_off_rand_0to1']['mean']:5.2f}% | "
                  f"{c['L8_comp_0to1']['mean']:5.2f}/{c['L8_other_0to1']['mean']:4.2f}%")


if __name__ == "__main__":
    main()
