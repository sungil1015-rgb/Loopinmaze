#!/usr/bin/env python3
"""Full 3-seed Part I + Part II + Part III evaluation for basis2-16 across all 7 2D Maze conditions:
  1. 100k_no_wall           (outputs/maze15_master_100k_no_wall/basis2-16_d128_h4_s{S})
  2. 100k_static_wall       (outputs/maze15_master_100k_static_wall/basis2-16_d128_h4_s{S})
  3. 100k_global            (outputs/maze15_master_100k_regctrl/basis2-16_d128_h4_s{S})
  4. 100k_static_wall_reg8  (outputs/maze15_master_100k_static_wall_reg8/basis2-16_d128_h4_s{S})
  5. 1m_global              (outputs/maze15_master_1m_global/basis2-16_d128_h4_s{S})
  6. 100k_wall_t0           (outputs/maze15_master_100k_regctrl_wall_t0/basis2-16_d128_h4_s{S})
  7. 1m_wall_t0             (outputs/maze15_master_1m_global_wall_t0/basis2-16_d128_h4_s{S})

Uses the EXACT same metric functions as eval_html_wall_t0_3seed.py / eval_2d_dual_state_proofs.py
plus Part II R=8 diagnostics (reg_drop on d50, Rewind L12<-L4, X-Swap cell flip, corridor norm outlier)
and learned alpha trajectory statistics.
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

from loopinmaze.data import MazeSplit, load_maze_dataset
from scripts.eval_2d_dual_state_proofs import (
    DEVICE,
    build_local_wall_masks,
    eval_proof1_one,
    eval_proof2_one,
    load_ckpt,
)
from scripts.eval_html_wall_t0_3seed import eval_l8_l16_transfer_norm
from scripts.eval_md_all_3seed import (
    collect_all17_and_geom,
    collect_l8_l16,
    eval_interventions_id,
    eval_split_exact,
    read_last_val_loss,
)
from scripts.eval_register_controls_8models import (
    build_adj_wall_targets,
    fit_shared_wall_probe_gpu,
)
from scripts.eval_wall_probe_v2 import (
    build_wall8_features,
    eval_logistic_probe_gpu,
    fit_logistic_probe_gpu,
)
from scripts.eval_wall_t0_vs_baseline import wall_pred0_acc

DATA_PATH = ROOT / "data/maze15_master_100k.pt"
PART_DIR = ROOT / "outputs/analysis/basis2_2d_full_parts"
OUT_JSON = ROOT / "outputs/analysis/basis2_2d_full_3seed_summary.json"
SEEDS = [0, 42, 123]


def cond_paths(seed: int) -> dict[str, Path]:
    return {
        "100k_no_wall":          ROOT / f"outputs/maze15_master_100k_no_wall/basis2-16_d128_h4_s{seed}",
        "100k_static_wall":      ROOT / f"outputs/maze15_master_100k_static_wall/basis2-16_d128_h4_s{seed}",
        "100k_global":           ROOT / f"outputs/maze15_master_100k_regctrl/basis2-16_d128_h4_s{seed}",
        "100k_static_wall_reg8": ROOT / f"outputs/maze15_master_100k_static_wall_reg8/basis2-16_d128_h4_s{seed}",
        "1m_global":             ROOT / f"outputs/maze15_master_1m_global/basis2-16_d128_h4_s{seed}",
        "100k_wall_t0":          ROOT / f"outputs/maze15_master_100k_regctrl_wall_t0/basis2-16_d128_h4_s{seed}",
        "1m_wall_t0":            ROOT / f"outputs/maze15_master_1m_global_wall_t0/basis2-16_d128_h4_s{seed}",
    }


def alpha_stats(model: torch.nn.Module) -> dict[str, float]:
    mats = model.alpha_matrices()  # dict[role] -> (16, 2)
    adj_list, pair_list = [], []
    for A in mats.values():
        An = F.normalize(A.float(), dim=-1)
        adj_list.append(float((An[:-1] * An[1:]).sum(-1).abs().mean().item()))
        c = (An @ An.T).abs()
        pair_list.append(float(((c.sum() - 16.0) / (16 * 15)).item()))
    return {"mean_adj_abs_cos": float(np.mean(adj_list)), "mean_all_abs_cos": float(np.mean(pair_list))}


@torch.no_grad()
def corridor_norm_outlier(model: torch.nn.Module, sp: MazeSplit, n_samples: int = 256) -> float:
    """Ratio of max corridor token L2 norm to median corridor token L2 norm at L16 (matches Part II)."""
    ratios = []
    N = min(n_samples, len(sp))
    for st in range(0, N, 64):
        en = min(st + 64, N)
        xb = sp.tokens[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h16 = model(xb, return_states=True)["states"][-1][:, : xb.shape[1], :].float()
        norms = h16.norm(dim=-1)  # (B, S)
        is_c = xb != 0
        for i in range(en - st):
            cn = norms[i][is_c[i]]
            ratios.append(float((cn.max() / cn.median().clamp_min(1e-6)).item()))
    return float(np.mean(ratios))


@torch.no_grad()
def eval_reg8_diagnostics(model: torch.nn.Module, sp_d50: MazeSplit, n_samples: int = 512) -> dict[str, float]:
    """Part II R=8 diagnostics on static_wall_reg8 (exact match with LOOP_WALL_REGISTER_FINDINGS.md):
      - clean_exact_d50
      - reg_drop_delta: block grid queries from reading register keys across all layers
      - rewind_L12_from_L4_delta: overwrite registers at L12 with L4 registers
      - xswap_cell_flip_pct: swap register states between maze i and maze (i+1) at L8
    """
    N = min(n_samples, len(sp_d50))
    S = sp_d50.tokens.shape[1]
    R = model.n_registers
    assert R > 0

    def exact_from_logits(logits: torch.Tensor, tok: torch.Tensor, tgt: torch.Tensor) -> int:
        preds = logits.argmax(dim=-1)
        corr = tok != 0
        ok = ((preds == tgt) | (~corr)).all(dim=1)
        return int(ok.sum().item())

    # Block mask: grid queries [0..S-1] cannot read register keys [S..S+R-1]
    drop_mask = torch.ones((1, 1, S + R, S + R), dtype=torch.bool, device=DEVICE)
    drop_mask[:, :, :S, S:] = False

    clean_ok, drop_ok, rewind_ok = 0, 0, 0
    xswap_flips, xswap_tot = 0, 0

    for st in range(0, N, 64):
        en = min(st + 64, N)
        xb = sp_d50.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sp_d50.targets[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Clean
            lg_clean = model(xb)
            clean_ok += exact_from_logits(lg_clean, xb, yb)
            pred_clean = lg_clean.argmax(dim=-1)

            # 2. Register Drop (block grid -> reg keys across all 16 layers)
            x = model._embed_with_registers(xb)
            e0 = x
            is_wall = model._wall_mask_with_registers(xb)
            for layer in model.layers:
                x = layer(x, return_attn=False, attn_mask=drop_mask, n_registers=R)
                x = torch.where(is_wall, e0, x)
            drop_ok += exact_from_logits(model.readout(x[:, :S]), xb, yb)

            # 3. Rewind L12 <- L4
            x = model._embed_with_registers(xb)
            reg_l4 = None
            for li, layer in enumerate(model.layers, start=1):
                x = layer(x, return_attn=False, attn_mask=None, n_registers=R)
                x = torch.where(is_wall, e0, x)
                if li == 4:
                    reg_l4 = x[:, S:].clone()
                if li == 12:
                    x = torch.cat([x[:, :S], reg_l4], dim=1)
            rewind_ok += exact_from_logits(model.readout(x[:, :S]), xb, yb)

            # 4. Cross-Maze Register Swap @ L8
            x = model._embed_with_registers(xb)
            for li, layer in enumerate(model.layers, start=1):
                x = layer(x, return_attn=False, attn_mask=None, n_registers=R)
                x = torch.where(is_wall, e0, x)
                if li == 8:
                    reg_swapped = torch.roll(x[:, S:], shifts=1, dims=0)
                    x = torch.cat([x[:, :S], reg_swapped], dim=1)
            pred_swap = model.readout(x[:, :S]).argmax(dim=-1)
            corr = xb != 0
            xswap_flips += int(((pred_swap != pred_clean) & corr).sum().item())
            xswap_tot += int(corr.sum().item())

    c_pct = clean_ok / N * 100.0
    d_pct = drop_ok / N * 100.0
    r_pct = rewind_ok / N * 100.0
    return {
        "clean_d50": c_pct,
        "reg_drop_d50": d_pct,
        "reg_drop_delta": d_pct - c_pct,
        "rewind_L12_L4_d50": r_pct,
        "rewind_delta": r_pct - c_pct,
        "xswap_cell_flip_pct": xswap_flips / max(1, xswap_tot) * 100.0,
    }


def run_seed(seed: int) -> None:
    t0 = time.time()
    PART_DIR.mkdir(parents=True, exist_ok=True)
    splits, _ = load_maze_dataset(DATA_PATH)
    n_tr, n_te = 384, 256
    tr_sp, te_id_sp, te_d50_sp, te_d58_sp, te_19_sp = (
        splits["val_id"], splits["test_id"], splits["test_ood_d50"], splits["test_ood_d58"], splits["zeroshot_19x19"]
    )
    tr_tok, te_id_tok, te_d58_tok, te_19_tok = tr_sp.tokens[:n_tr], te_id_sp.tokens[:n_te], te_d58_sp.tokens[:n_te], te_19_sp.tokens[:n_te]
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
    tr_adj_mt, te_adj_mt = torch.from_numpy(tr_adj_m), torch.from_numpy(te_adj_m)
    tr_adj_yt, te_adj_yt = torch.from_numpy(tr_adj_y[tr_adj_m]).float(), torch.from_numpy(te_adj_y[te_adj_m]).float()
    te_adj_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 225)[te_adj_mt]
    masks_d58 = build_local_wall_masks(te_d58_sp.tokens[:512], te_d58_sp.targets[:512], 15)

    out: dict[str, Any] = {"seed": seed, "conditions": {}}
    for cname, rdir in cond_paths(seed).items():
        print(f"[s{seed}] Evaluating {cname} ({rdir.name})...", flush=True)
        m = load_ckpt(rdir / "checkpoint_best_val.pt")
        bench = {spn: eval_split_exact(m, splits[spn]) for spn in ("test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19")}
        bench["val_id_loss"] = read_last_val_loss(rdir)
        entry: dict[str, Any] = {
            "bench": bench,
            "alpha": alpha_stats(m),
            "corr_norm_outlier_id": corridor_norm_outlier(m, te_id_sp, 256),
        }

        if cname == "100k_static_wall_reg8":
            entry["reg8"] = eval_reg8_diagnostics(m, te_d50_sp, 512)

        if cname in ("100k_global", "1m_global", "100k_wall_t0", "1m_wall_t0"):
            w0_acc, w0_ldiff = wall_pred0_acc(m, te_id_sp)
            entry["wall_pred0_acc"] = w0_acc
            entry["wall_mean_logit_diff"] = w0_ldiff

            H_tr, _ = collect_all17_and_geom(m, tr_sp, n_tr, compute_geom=False)
            H_id, _ = collect_all17_and_geom(m, te_id_sp, n_te, compute_geom=False)
            H_d58 = collect_l8_l16(m, te_d58_sp, n_te)
            H_19 = collect_l8_l16(m, te_19_sp, n_te)

            sf = fit_shared_wall_probe_gpu(H_tr, tr_adj_m, tr_adj_y, H_id, te_adj_m, te_adj_y)
            entry["shared_wall_L8"] = sf[7]
            entry["shared_wall_L16"] = sf[15]

            # L16 wall8 meanpool (19x19 transfer) & wall8 concat (id / 19x19 full recovery)
            w2c = {}
            for fn, mode in [("wall8_mean_D", "meanpool"), ("wall8_concat_8D", "concat")]:
                F_tr = build_wall8_features(H_tr[16], tr_tok, 15, mode)[tr_c]
                F_id = build_wall8_features(H_id[16], te_id_tok, 15, mode)[te_id_c]
                F_d58 = build_wall8_features(H_d58[16], te_d58_tok, 15, mode)[te_d58_c]
                F_19 = build_wall8_features(H_19[16], te_19_tok, 19, mode)[te_19_c]
                lin, mu, sd = fit_logistic_probe_gpu(F_tr, tr_y_corr)
                w2c[fn] = {
                    "test_id": eval_logistic_probe_gpu(lin, mu, sd, F_id, te_id_y, te_id_mids, n_te),
                    "test_ood_d58": eval_logistic_probe_gpu(lin, mu, sd, F_d58, te_d58_y, te_d58_mids, n_te),
                    "zeroshot_19x19": eval_logistic_probe_gpu(lin, mu, sd, F_19, te_19_y, te_19_mids, n_te),
                }
            entry["wall2corr_L16"] = w2c
            entry["interventions_id"] = eval_interventions_id(m, te_id_sp, n_samples=256)

            p1_id = eval_proof1_one(m, te_id_sp, n_samples=256, compute_attn_flow=False)
            p1_58 = eval_proof1_one(m, te_d58_sp, n_samples=256, compute_attn_flow=False)
            xfer = eval_l8_l16_transfer_norm(m, tr_sp.slice(n_tr), te_id_sp.slice(n_te), tr_adj_mt, tr_adj_yt, te_adj_mt, te_adj_yt, te_adj_mids)
            p2 = eval_proof2_one(m, te_d58_sp, n_samples=512, local_masks=masks_d58, seed_rng=seed)
            entry["part3"] = {
                "id_Eout_W16": p1_id["E_out1_wall_pct"][15],
                "d58_Eout_W16": p1_58["E_out1_wall_pct"][15],
                "d58_cos816_W": p1_58["conveyor"]["cos_L8_L16_wall"],
                "d58_cos816_C": p1_58["conveyor"]["cos_L8_L16_corr"],
                "L8_to_L16_f1": xfer["L8_to_L16_f1"],
                "mean_ablate_L8_dEx": p2["timewarp_and_swap"]["mean_ablate_L8"]["delta_exact"],
                "L8_off_plus2D_0to1": p2["local_steering"]["L8"]["off_plus_delta"]["off_adj_flip_0to1_pct"],
                "L8_off_rand_0to1": p2["local_steering"]["L8"]["off_plus_rand"]["off_adj_flip_0to1_pct"],
            }

        out["conditions"][cname] = entry
        del m
        torch.cuda.empty_cache()

    (PART_DIR / f"seed_{seed}.json").write_text(json.dumps(out, indent=2))
    print(f"[s{seed}] Saved part in {time.time() - t0:.1f}s!", flush=True)


def agg_dict(dicts: list[Any]) -> Any:
    first = dicts[0]
    if isinstance(first, dict):
        return {k: agg_dict([d[k] for d in dicts]) for k in first}
    if isinstance(first, (int, float)):
        arr = np.array(dicts, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std()), "vals": [float(x) for x in arr]}
    return first


def run_merge() -> None:
    parts = [json.loads((PART_DIR / f"seed_{s}.json").read_text()) for s in SEEDS]
    merged = {
        "seeds": SEEDS,
        "per_seed": {str(s): p["conditions"] for s, p in zip(SEEDS, parts)},
        "summary": agg_dict([p["conditions"] for p in parts]),
    }
    OUT_JSON.write_text(json.dumps(merged, indent=2))
    print(f"Merged -> {OUT_JSON}")
    print("\n=== BASIS2-16 2D MAZE FULL 3-SEED BENCHMARK SUMMARY (n=4096) ===")
    print(f"{'Condition':22s} | {'test_id':>11s} | {'ood_d50':>11s} | {'ood_d58':>11s} | {'19x19':>11s} | {'adj|cos|':>8s}")
    for cname, cd in merged["summary"].items():
        b = cd["bench"]
        f = lambda k: f"{b[k]['mean']:5.1f}±{b[k]['std']:4.1f}"
        print(f"{cname:22s} | {f('test_id'):>11s} | {f('test_ood_d50'):>11s} | {f('test_ood_d58'):>11s} | {f('zeroshot_19x19'):>11s} | {cd['alpha']['mean_adj_abs_cos']['mean']:8.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["seed", "merge"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.worker == "seed":
        run_seed(args.seed)
    else:
        run_merge()


if __name__ == "__main__":
    main()
