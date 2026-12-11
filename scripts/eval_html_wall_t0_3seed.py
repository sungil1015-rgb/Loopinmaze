#!/usr/bin/env python3
"""Full 3-seed HTML Part I + Appendix A + Part III evaluation for ALL wall_loss_target=0 models:
  - 8 models (100k, 0.21M~3.54M): ouro-1x16/2x8/4x4_d128, ouro-1x16_d512, ouro-2x8_d384,
                                  basis2-16_d128, deep-16_d64, deep-16_d128
  - 4 models (1M, Core-4 d128):   ouro-1x16/2x8/4x4_d128, deep-16_d128

Workers:
  --worker seed --seed {0,42,123} : All HTML Part I benchmarks + probes (SharedWall, Wall8-Concat,
                                    Wall8-MeanPool L8/L16, 1-Wall pos/nb4/plen, attn geom,
                                    block_w2w/block_c2w) + Part III (E_out, cos, L8->L16 transfer,
                                    Mean-Ablate @L8, local +2D steering) for that seed
  --worker merge                  : Merge 3 seeds -> outputs/analysis/wall_t0_html_3seed_summary.json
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
    load_ckpt,
)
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
    build_local_global_targets,
    build_wall8_features,
    eval_logistic_probe_gpu,
    fit_logistic_probe_gpu,
    ridge_multibit_acc_gpu,
    ridge_r2_gpu,
)
from scripts.eval_wall_t0_vs_baseline import wall_pred0_acc

DATA_PATH = ROOT / "data/maze15_master_100k.pt"
PART_DIR = ROOT / "outputs/analysis/wall_t0_html_parts"
OUT_JSON = ROOT / "outputs/analysis/wall_t0_html_3seed_summary.json"
SEEDS = [0, 42, 123]


def roster_100k(seed: int) -> list[tuple[str, Path]]:
    return [
        ("ouro-1x16_d128", ROOT / f"outputs/maze15_master_100k_wall_t0/ouro-1x16_d128_h4_s{seed}"),
        ("ouro-2x8_d128",  ROOT / f"outputs/maze15_master_100k_wall_t0/ouro-2x8_d128_h4_s{seed}"),
        ("ouro-4x4_d128",  ROOT / f"outputs/maze15_master_100k_wall_t0/ouro-4x4_d128_h4_s{seed}"),
        ("ouro-1x16_d512", ROOT / f"outputs/maze15_master_100k_regctrl_wall_t0/ouro-1x16_d512_h16_s{seed}"),
        ("ouro-2x8_d384",  ROOT / f"outputs/maze15_master_100k_regctrl_wall_t0/ouro-2x8_d384_h12_s{seed}"),
        ("basis2-16_d128", ROOT / f"outputs/maze15_master_100k_regctrl_wall_t0/basis2-16_d128_h4_s{seed}"),
        ("deep-16_d64",    ROOT / f"outputs/maze15_master_100k_regctrl_wall_t0/deep-16_d64_h2_s{seed}"),
        ("deep-16_d128",   ROOT / f"outputs/maze15_master_100k_wall_t0/deep-16_d128_h4_s{seed}"),
    ]


def roster_1m(seed: int) -> list[tuple[str, Path]]:
    return [
        (f"{arch}_d128", ROOT / f"outputs/maze15_master_1m_global_wall_t0/{arch}_d128_h4_s{seed}")
        for arch in CORE4_ARCHS
    ]


@torch.no_grad()
def eval_l8_l16_transfer_norm(
    model: torch.nn.Module,
    tr_sp: MazeSplit,
    te_sp: MazeSplit,
    tr_am: torch.Tensor,
    tr_ay: torch.Tensor,
    te_am: torch.Tensor,
    te_ay: torch.Tensor,
    te_amids: torch.Tensor,
) -> dict[str, float]:
    def get_norm_pair(sp: MazeSplit) -> tuple[torch.Tensor, torch.Tensor]:
        N, S = sp.tokens.shape
        D = model.cfg.dim
        h8 = torch.empty((N, S, D), dtype=torch.float32)
        h16 = torch.empty((N, S, D), dtype=torch.float32)
        for st in range(0, N, 128):
            en = min(st + 128, N)
            xb = sp.tokens[st:en].to(DEVICE, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sts = model(xb, return_states=True)["states"]
                h8[st:en] = model.norm(sts[7]).float().cpu()
                h16[st:en] = model.norm(sts[15]).float().cpu()
        return h8, h16

    tr8, tr16 = get_norm_pair(tr_sp)
    te8, te16 = get_norm_pair(te_sp)
    lin8, mu8, sd8 = fit_logistic_probe_gpu(tr8[tr_am], tr_ay)
    lin16, mu16, sd16 = fit_logistic_probe_gpu(tr16[tr_am], tr_ay)
    n_te = len(te_sp)
    return {
        "L8_f1": eval_logistic_probe_gpu(lin8, mu8, sd8, te8[te_am], te_ay, te_amids, n_te)["f1"],
        "L16_f1": eval_logistic_probe_gpu(lin16, mu16, sd16, te16[te_am], te_ay, te_amids, n_te)["f1"],
        "L8_to_L16_f1": eval_logistic_probe_gpu(lin8, mu8, sd8, te16[te_am], te_ay, te_amids, n_te)["f1"],
    }


def run_seed(seed: int) -> None:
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

    masks_d58 = build_local_wall_masks(te_d58_sp.tokens[:512], te_d58_sp.targets[:512], 15)

    def eval_one(rdir: Path, full_shared: bool, run_causal: bool) -> dict[str, Any]:
        m = load_ckpt(rdir / "checkpoint_best_val.pt")
        # 1. Full n=4096 bench + val_id_loss + wall_pred0_acc
        bench = {spn: eval_split_exact(m, splits[spn]) for spn in ("test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19")}
        bench["val_id_loss"] = read_last_val_loss(rdir)
        w0_acc, w0_ldiff = wall_pred0_acc(m, te_id_sp)

        # 2. HTML Part I probes (100% matching eval_md_all_3seed.py)
        H_tr, _ = collect_all17_and_geom(m, tr_sp, n_tr, compute_geom=False)
        H_id, geom = collect_all17_and_geom(m, te_id_sp, n_te, compute_geom=True)
        H_d58 = collect_l8_l16(m, te_d58_sp, n_te)
        H_19 = collect_l8_l16(m, te_19_sp, n_te)
        interv = eval_interventions_id(m, te_id_sp, n_samples=256)

        shared_l8, shared_l16 = None, None
        if full_shared:
            sf = fit_shared_wall_probe_gpu(H_tr, tr_adj_m, tr_adj_y, H_id, te_adj_m, te_adj_y)
            shared_l8, shared_l16 = sf[7], sf[15]

        w1 = {}
        for l in (8, 16):
            lin, mu, sd = fit_logistic_probe_gpu(H_tr[l][tr_adj_mt], tr_adj_yt)
            w1[f"L{l}_f1"] = eval_logistic_probe_gpu(lin, mu, sd, H_id[l][te_adj_mt], te_adj_yt, te_adj_mids, n_te)["f1"]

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

        # 3. Part III geometry & transfer (+ causal for 100k 8-models)
        p1_id = eval_proof1_one(m, te_id_sp, n_samples=256, compute_attn_flow=False)
        p1_58 = eval_proof1_one(m, te_d58_sp, n_samples=256, compute_attn_flow=False)
        xfer = eval_l8_l16_transfer_norm(m, tr_sp.slice(n_tr), te_id_sp.slice(n_te), tr_adj_mt, tr_adj_yt, te_adj_mt, te_adj_yt, te_adj_mids)
        part3 = {
            "id_Eout_C16": p1_id["E_out1_corr_pct"][15],
            "id_Eout_W16": p1_id["E_out1_wall_pct"][15],
            "d58_Eout_C16": p1_58["E_out1_corr_pct"][15],
            "d58_Eout_W16": p1_58["E_out1_wall_pct"][15],
            "d58_cos816_C": p1_58["conveyor"]["cos_L8_L16_corr"],
            "d58_cos816_W": p1_58["conveyor"]["cos_L8_L16_wall"],
            "id_W_over_C_norm16": p1_id["wall_over_corr_norm"][15],
            "xfer": xfer,
        }
        if run_causal:
            p2 = eval_proof2_one(m, te_d58_sp, n_samples=512, local_masks=masks_d58, seed_rng=seed)
            part3["causal_d58"] = {
                "clean": p2["clean_exact"],
                "freeze_L4": p2["freeze_curve"]["L4"]["exact"],
                "freeze_L8": p2["freeze_curve"]["L8"]["exact"],
                "mean_ablate_L8_dEx": p2["timewarp_and_swap"]["mean_ablate_L8"]["delta_exact"],
                "L8_off_plus2D_0to1": p2["local_steering"]["L8"]["off_plus_delta"]["off_adj_flip_0to1_pct"],
                "L8_off_rand_0to1": p2["local_steering"]["L8"]["off_plus_rand"]["off_adj_flip_0to1_pct"],
                "L8_comp_0to1": p2["local_steering"]["L8"]["comp_plus_delta"]["comp_flip_0to1_pct"],
                "L8_other_0to1": p2["local_steering"]["L8"]["comp_plus_delta"]["other_flip_0to1_pct"],
            }

        del m
        torch.cuda.empty_cache()
        return {
            "bench": bench,
            "wall_pred0_acc": w0_acc,
            "wall_mean_logit_diff": w0_ldiff,
            "attn_geom": geom,
            "interventions_id": interv,
            "shared_wall_L8": shared_l8,
            "shared_wall_L16": shared_l16,
            "wall1_adj": w1,
            "local_global": lg,
            "wall2corr": w2c,
            "part3": part3,
        }

    out: dict[str, Any] = {"seed": seed, "100k_wall_t0": {}, "1m_wall_t0": {}}
    for name, rdir in roster_100k(seed):
        r = eval_one(rdir, full_shared=True, run_causal=True)
        out["100k_wall_t0"][name] = r
        print(
            f"[wt0 s{seed:<3d}] 100k {name:14s}: d58={r['bench']['test_ood_d58']:5.1f} 19={r['bench']['zeroshot_19x19']:5.1f} | "
            f"ShL8={r['shared_wall_L8']:4.1f} Cat16(id/19)={r['wall2corr']['L16']['wall8_concat_8D']['test_id']['exact']:4.1f}/{r['wall2corr']['L16']['wall8_concat_8D']['zeroshot_19x19']['exact']:4.1f} | "
            f"Mn16_19={r['wall2corr']['L16']['wall8_mean_D']['zeroshot_19x19']['f1']:4.1f} | "
            f"EoutW58={r['part3']['d58_Eout_W16']:4.1f}% xfer={r['part3']['xfer']['L8_to_L16_f1']:4.1f}% mAb8={r['part3']['causal_d58']['mean_ablate_L8_dEx']:+5.1f}",
            flush=True,
        )
    for name, rdir in roster_1m(seed):
        r = eval_one(rdir, full_shared=False, run_causal=False)
        out["1m_wall_t0"][name] = r
        print(
            f"[wt0 s{seed:<3d}]  1M  {name:14s}: d58={r['bench']['test_ood_d58']:5.1f} 19={r['bench']['zeroshot_19x19']:5.1f} "
            f"vl={r['bench']['val_id_loss']:.5f} | Cat16_id={r['wall2corr']['L16']['wall8_concat_8D']['test_id']['exact']:4.1f} "
            f"Mn16_19={r['wall2corr']['L16']['wall8_mean_D']['zeroshot_19x19']['f1']:4.1f} EoutW58={r['part3']['d58_Eout_W16']:4.1f}%",
            flush=True,
        )

    (PART_DIR / f"wall_t0_html_s{seed}.json").write_text(json.dumps(out, indent=2))
    print(f"[wt0 s{seed}] DONE in {time.time()-t0:.1f}s", flush=True)


def agg_rec(objs: list[Any]) -> Any:
    first = objs[0]
    if isinstance(first, dict):
        return {k: agg_rec([o[k] for o in objs]) for k in first.keys()}
    if isinstance(first, list):
        return [agg_rec([o[i] for o in objs]) for i in range(len(first))]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        arr = np.array(objs, dtype=np.float64)
        dec = 5 if (abs(float(arr.mean())) < 0.05 and any(isinstance(x, float) for x in objs)) else (3 if abs(float(arr.mean())) < 1.5 else 2)
        return {"mean": round(float(arr.mean()), dec), "std": round(float(arr.std(ddof=0)), dec), "per_seed": [round(float(x), dec) for x in objs]}
    return first


def run_merge() -> None:
    parts = [json.loads((PART_DIR / f"wall_t0_html_s{s}.json").read_text()) for s in SEEDS]
    merged = {
        "seeds": SEEDS,
        "100k_wall_t0": agg_rec([p["100k_wall_t0"] for p in parts]),
        "1m_wall_t0": agg_rec([p["1m_wall_t0"] for p in parts]),
    }
    OUT_JSON.write_text(json.dumps(merged, indent=2))
    print(f"MERGED WALL_T0 HTML 3-SEED SUMMARY -> {OUT_JSON}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["seed", "merge"], required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.worker == "seed":
        run_seed(args.seed)
    else:
        run_merge()


if __name__ == "__main__":
    main()
