#!/usr/bin/env python3
"""Full 3-seed evaluation for hash2-16 across ALL 8 2D Maze HTML report conditions:
  1. 100k_no_wall           (Sec 1)
  2. 100k_static_wall       (Sec 1, 4, 5-B, 6-D)
  3. 100k_global            (Sec 1, 2-A/B/C, 3-B, 6-A/B/D, App A)
  4. 100k_static_wall_reg8  (Sec 4, 5-A/B)
  5. 100k_static_wall_grid9 (App B)
  6. 1m_global              (Sec 3-B, 7-B)
  7. 100k_wall_t0           (Sec 7-A)
  8. 1m_wall_t0             (Sec 7-B)

Saves merged 3-seed JSON -> outputs/analysis/hash2_2d_full_3seed_summary.json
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
    build_local_global_targets,
    build_wall8_features,
    eval_logistic_probe_gpu,
    fit_logistic_probe_gpu,
    ridge_multibit_acc_gpu,
    ridge_r2_gpu,
)
from scripts.eval_wall_t0_vs_baseline import wall_pred0_acc

DATA_PATH = ROOT / "data/maze15_master_100k.pt"
PART_DIR = ROOT / "outputs/analysis/hash2_2d_full_parts"
OUT_JSON = ROOT / "outputs/analysis/hash2_2d_full_3seed_summary.json"
SEEDS = [0, 42, 123]


def cond_paths(seed: int) -> dict[str, Path]:
    return {
        "100k_no_wall":          ROOT / f"outputs/maze15_master_100k_no_wall/hash2-16_d128_h4_s{seed}",
        "100k_static_wall":      ROOT / f"outputs/maze15_master_100k_static_wall/hash2-16_d128_h4_s{seed}",
        "100k_global":           ROOT / f"outputs/maze15_master_100k_regctrl/hash2-16_d128_h4_s{seed}",
        "100k_static_wall_reg8": ROOT / f"outputs/maze15_master_100k_static_wall_reg8/hash2-16_d128_h4_s{seed}",
        "100k_static_wall_grid9":ROOT / f"outputs/maze15_master_100k_static_wall_grid9/hash2-16_d128_h4_s{seed}",
        "1m_global":             ROOT / f"outputs/maze15_master_1m_global/hash2-16_d128_h4_s{seed}",
        "100k_wall_t0":          ROOT / f"outputs/maze15_master_100k_regctrl_wall_t0/hash2-16_d128_h4_s{seed}",
        "1m_wall_t0":            ROOT / f"outputs/maze15_master_1m_global_wall_t0/hash2-16_d128_h4_s{seed}",
    }


@torch.no_grad()
def eval_maxmed_norm(model: torch.nn.Module, sp: MazeSplit, n: int = 256) -> dict[str, float]:
    S = sp.tokens.shape[1]
    R = model.n_registers
    all_r, l16_r, reg_corr_r = [], [], []
    for st in range(0, min(n, len(sp)), 64):
        en = min(st + 64, min(n, len(sp)))
        xb = sp.tokens[st:en].to(DEVICE, dtype=torch.long)
        is_c = xb != 0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sts = model(xb, return_states=True)["states"]
        for bi in range(en - st):
            per_l = []
            for h in sts:
                cn = h[bi, :S][is_c[bi]].float().norm(dim=-1)
                per_l.append(float((cn.max() / cn.median().clamp_min(1e-6)).item()))
            all_r.append(np.mean(per_l))
            l16_r.append(per_l[-1])
            if R > 0:
                h16 = sts[-1][bi].float()
                cn16 = h16[:S][is_c[bi]].norm(dim=-1).mean()
                rn16 = h16[S:].norm(dim=-1).mean()
                reg_corr_r.append(float((rn16 / cn16.clamp_min(1e-6)).item()))
    out = {"all_layer_maxmed": float(np.mean(all_r)), "l16_maxmed": float(np.mean(l16_r))}
    if reg_corr_r:
        out["l16_reg_over_corr_norm"] = float(np.mean(reg_corr_r))
    return out


@torch.no_grad()
def eval_reg_timewarp_and_drop(model: torch.nn.Module, sp_d50: MazeSplit, n_tw: int = 256, n_drop: int = 512) -> dict[str, float]:
    S = sp_d50.tokens.shape[1]
    R = model.n_registers
    assert R > 0

    def ex(lg: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> int:
        pr = lg.argmax(-1)
        c = x != 0
        return int(((pr == y) | (~c)).all(1).sum().item())

    # 1. reg_drop on n_drop=512
    drop_mask = torch.ones((1, 1, S + R, S + R), dtype=torch.bool, device=DEVICE)
    drop_mask[:, :, :S, S:] = False
    c_drop_ok = d_drop_ok = 0
    for st in range(0, min(n_drop, len(sp_d50)), 64):
        en = min(st + 64, min(n_drop, len(sp_d50)))
        xb = sp_d50.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sp_d50.targets[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            c_drop_ok += ex(model(xb), xb, yb)
            x = model._embed_with_registers(xb)
            e0 = x
            iw = model._wall_mask_with_registers(xb)
            for lyr in model.layers:
                x = lyr(x, return_attn=False, attn_mask=drop_mask, n_registers=R)
                x = torch.where(iw, e0, x)
            d_drop_ok += ex(model.readout(x[:, :S]), xb, yb)

    # 2. Time-warp & X-Swap L4 on n_tw=256 (exact match with Sec 5-A & App B)
    c_ok = f0_ok = f4_ok = rw_ok = xfl = xtot = 0
    for st in range(0, min(n_tw, len(sp_d50)), 64):
        en = min(st + 64, min(n_tw, len(sp_d50)))
        xb = sp_d50.tokens[st:en].to(DEVICE, dtype=torch.long)
        yb = sp_d50.targets[st:en].to(DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lgc = model(xb)
            c_ok += ex(lgc, xb, yb)
            pc = lgc.argmax(-1)
            e0 = model._embed_with_registers(xb)
            iw = model._wall_mask_with_registers(xb)

            # Freeze @L0
            x = e0.clone()
            r0 = e0[:, S:].clone()
            for lyr in model.layers:
                x = lyr(x, return_attn=False, attn_mask=None, n_registers=R)
                x = torch.where(iw, e0, x)
                x = torch.cat([x[:, :S], r0], dim=1)
            f0_ok += ex(model.readout(x[:, :S]), xb, yb)

            # Freeze @L4
            x = e0.clone()
            r4 = None
            for li, lyr in enumerate(model.layers, 1):
                x = lyr(x, return_attn=False, attn_mask=None, n_registers=R)
                x = torch.where(iw, e0, x)
                if li == 4:
                    r4 = x[:, S:].clone()
                if li > 4:
                    x = torch.cat([x[:, :S], r4], dim=1)
            f4_ok += ex(model.readout(x[:, :S]), xb, yb)

            # Rewind L12 <- L4
            x = e0.clone()
            r4 = None
            for li, lyr in enumerate(model.layers, 1):
                x = lyr(x, return_attn=False, attn_mask=None, n_registers=R)
                x = torch.where(iw, e0, x)
                if li == 4:
                    r4 = x[:, S:].clone()
                if li == 12:
                    x = torch.cat([x[:, :S], r4], dim=1)
            rw_ok += ex(model.readout(x[:, :S]), xb, yb)

            # X-Swap L4
            x = e0.clone()
            for li, lyr in enumerate(model.layers, 1):
                x = lyr(x, return_attn=False, attn_mask=None, n_registers=R)
                x = torch.where(iw, e0, x)
                if li == 4:
                    x = torch.cat([x[:, :S], torch.roll(x[:, S:], 1, dims=0)], dim=1)
            ps = model.readout(x[:, :S]).argmax(-1)
            corr = xb != 0
            xfl += int(((ps != pc) & corr).sum().item())
            xtot += int(corr.sum().item())

    cp = c_ok / n_tw * 100.0
    return {
        "reg_drop_delta_512": (d_drop_ok - c_drop_ok) / n_drop * 100.0,
        "clean_d50_256": cp,
        "freeze_L0_delta": f0_ok / n_tw * 100.0 - cp,
        "freeze_L4_delta": f4_ok / n_tw * 100.0 - cp,
        "rewind_L12_L4_delta": rw_ok / n_tw * 100.0 - cp,
        "xswap_L4_cell_flip_pct": xfl / max(1, xtot) * 100.0,
    }


def _is_connected(pred2d: np.ndarray, g2d: np.ndarray) -> bool:
    sr, sc = map(int, np.argwhere(g2d == 2)[0])
    gr, gc = map(int, np.argwhere(g2d == 3)[0])
    if pred2d[sr, sc] != 1 or pred2d[gr, gc] != 1:
        return False
    q = deque([(sr, sc)])
    seen = {(sr, sc)}
    while q:
        r, c = q.popleft()
        if (r, c) == (gr, gc):
            return True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 15 and 0 <= nc < 15 and pred2d[nr, nc] == 1 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return False


def _has_cycle(pred2d: np.ndarray) -> bool:
    nodes = [(int(r), int(c)) for r, c in np.argwhere(pred2d == 1)]
    if not nodes:
        return False
    nset = set(nodes)
    seen = set()
    for start in nodes:
        if start in seen:
            continue
        q = deque([(start, None)])
        seen.add(start)
        while q:
            u, par = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                v = (u[0] + dr, u[1] + dc)
                if v in nset:
                    if v not in seen:
                        seen.add(v)
                        q.append((v, u))
                    elif v != par:
                        return True
    return False


@torch.no_grad()
def eval_sec6d_sw_vs_gl(m_sw: torch.nn.Module, m_gl: torch.nn.Module, sp_d58: MazeSplit) -> dict[str, float]:
    N, S = sp_d58.tokens.shape
    def run_p(m):
        p14 = np.empty((N, S), dtype=np.uint8)
        p16 = np.empty((N, S), dtype=np.uint8)
        for st in range(0, N, 256):
            en = min(st + 256, N)
            xb = sp_d58.tokens[st:en].to(DEVICE, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sts = m(xb, return_states=True)["states"]
                p14[st:en] = m.readout(sts[13][:, :S]).argmax(-1).cpu().numpy()
                p16[st:en] = m.readout(sts[15][:, :S]).argmax(-1).cpu().numpy()
        return p14, p16

    sw14, sw16 = run_p(m_sw)
    gl14, gl16 = run_p(m_gl)
    tok_np, tgt_np = sp_d58.tokens.numpy(), sp_d58.targets.numpy()
    corr = tok_np != 0
    sw14_ex = float(((sw14 == tgt_np) | (~corr)).all(1).mean() * 100.0)
    gl14_ex = float(((gl14 == tgt_np) | (~corr)).all(1).mean() * 100.0)
    sw_ok = ((sw16 == tgt_np) | (~corr)).all(1)
    gl_ok = ((gl16 == tgt_np) | (~corr)).all(1)
    rescued = np.where((~sw_ok) & gl_ok)[0]
    pbreak = fn_cnt = cyc = 0
    for idx in rescued:
        pr2 = (sw16[idx] * corr[idx]).reshape(15, 15)
        g2 = tok_np[idx].reshape(15, 15)
        if not _is_connected(pr2, g2):
            pbreak += 1
            if ((tgt_np[idx] == 1) & (sw16[idx] == 0) & corr[idx]).any():
                fn_cnt += 1
        elif _has_cycle(pr2):
            cyc += 1
    nres = max(1, len(rescued))
    return {
        "n_rescued": float(len(rescued)),
        "path_break_pct": pbreak / nres * 100.0,
        "pure_fn_pct": fn_cnt / nres * 100.0,
        "cycle_pct": cyc / nres * 100.0,
        "sw_L14_exact": sw14_ex,
        "gl_L14_exact": gl14_ex,
    }


def run_seed(seed: int) -> None:
    t0 = time.time()
    PART_DIR.mkdir(parents=True, exist_ok=True)
    splits, _ = load_maze_dataset(DATA_PATH)
    n_tr, n_te = 384, 256
    tr_sp, te_id_sp, te_d50_sp, te_d58_sp, te_19_sp = (
        splits["val_id"], splits["test_id"], splits["test_ood_d50"], splits["test_ood_d58"], splits["zeroshot_19x19"]
    )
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
    tr_adj_mt, te_adj_mt = torch.from_numpy(tr_adj_m), torch.from_numpy(te_adj_m)
    tr_adj_yt, te_adj_yt = torch.from_numpy(tr_adj_y[tr_adj_m]).float(), torch.from_numpy(te_adj_y[te_adj_m]).float()
    te_adj_mids = torch.arange(n_te).unsqueeze(1).expand(n_te, 225)[te_adj_mt]
    masks_d58 = build_local_wall_masks(te_d58_sp.tokens[:512], te_d58_sp.targets[:512], 15)

    out: dict[str, Any] = {"seed": seed, "conditions": {}}
    paths = cond_paths(seed)

    for cname, rdir in paths.items():
        print(f"[hash2 s{seed}] Evaluating {cname}...", flush=True)
        m = load_ckpt(rdir / "checkpoint_best_val.pt")
        bench = {spn: eval_split_exact(m, splits[spn]) for spn in ("test_id", "test_ood_d50", "test_ood_d58", "zeroshot_19x19")}
        bench["val_id_loss"] = read_last_val_loss(rdir)
        entry: dict[str, Any] = {"bench": bench}

        if cname in ("100k_static_wall", "100k_static_wall_reg8", "100k_static_wall_grid9"):
            entry["norm"] = eval_maxmed_norm(m, te_id_sp, 256)
        if cname in ("100k_static_wall_reg8", "100k_static_wall_grid9"):
            entry["reg_diag"] = eval_reg_timewarp_and_drop(m, te_d50_sp, 256, 512)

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

            # Sec 2-B, 2-C: L8 & L16 wall8 meanpool + concat
            w2c = {}
            layers_to_probe = (8, 16) if cname == "100k_global" else (16,)
            for l in layers_to_probe:
                w2c[f"L{l}"] = {}
                for fn, mode in [("wall8_mean_D", "meanpool"), ("wall8_concat_8D", "concat")]:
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
            entry["wall2corr"] = w2c
            entry["interventions_id"] = eval_interventions_id(m, te_id_sp, n_samples=256)

            # Appendix A (100k_global L16 local vs global on 1 wall / 1 corr)
            if cname == "100k_global":
                Xw_tr, Xw_te = H_tr[16][tr_w], H_id[16][te_id_w]
                Xc_tr, Xc_te = H_tr[16][tr_c], H_id[16][te_id_c]
                entry["appA_L16"] = {
                    "wall_pos_r2": ridge_r2_gpu(Xw_tr, tr_lg["pos_rc"][tr_w], Xw_te, te_lg["pos_rc"][te_id_w]),
                    "wall_nb4_acc": ridge_multibit_acc_gpu(Xw_tr, tr_lg["local_nb4"][tr_w], Xw_te, te_lg["local_nb4"][te_id_w]),
                    "wall_plen_r2": ridge_r2_gpu(Xw_tr, tr_lg["path_len"][tr_w], Xw_te, te_lg["path_len"][te_id_w]),
                    "corr_plen_r2": ridge_r2_gpu(Xc_tr, tr_lg["path_len"][tr_c], Xc_te, te_lg["path_len"][te_id_c]),
                }

            # Part III geometry + causal @L8
            p1_id = eval_proof1_one(m, te_id_sp, n_samples=256, compute_attn_flow=False)
            p1_58 = eval_proof1_one(m, te_d58_sp, n_samples=256, compute_attn_flow=False)
            xfer = eval_l8_l16_transfer_norm(m, tr_sp.slice(n_tr), te_id_sp.slice(n_te), tr_adj_mt, tr_adj_yt, te_adj_mt, te_adj_yt, te_adj_mids)
            p2 = eval_proof2_one(m, te_d58_sp, n_samples=512, local_masks=masks_d58, seed_rng=seed)
            entry["part3"] = {
                "id_Eout_C16": p1_id["E_out1_corr_pct"][15],
                "id_Eout_W16": p1_id["E_out1_wall_pct"][15],
                "d58_Eout_C16": p1_58["E_out1_corr_pct"][15],
                "d58_Eout_W16": p1_58["E_out1_wall_pct"][15],
                "d58_cos816_W": p1_58["conveyor"]["cos_L8_L16_wall"],
                "d58_cos816_C": p1_58["conveyor"]["cos_L8_L16_corr"],
                "id_W_over_C_norm16": p1_id["wall_over_corr_norm"][15],
                "L8_to_L16_f1": xfer["L8_to_L16_f1"],
                "mean_ablate_L8_dEx": p2["timewarp_and_swap"]["mean_ablate_L8"]["delta_exact"],
                "ablate_won_L8_dEx": p2["local_steering"]["L8"]["ablate_won"]["delta_exact"],
                "ablate_woff_L8_dEx": p2["local_steering"]["L8"]["ablate_woff"]["delta_exact"],
                "L8_off_plus2D_0to1": p2["local_steering"]["L8"]["off_plus_delta"]["off_adj_flip_0to1_pct"],
                "L8_off_rand_0to1": p2["local_steering"]["L8"]["off_plus_rand"]["off_adj_flip_0to1_pct"],
                "L8_comp_0to1": p2["local_steering"]["L8"]["comp_plus_delta"]["comp_flip_0to1_pct"],
                "L8_other_0to1": p2["local_steering"]["L8"]["comp_plus_delta"]["other_flip_0to1_pct"],
            }

        out["conditions"][cname] = entry
        del m
        torch.cuda.empty_cache()

    # Sec 6-D: 100k SW -> GL rescued failure taxonomy
    m_sw = load_ckpt(paths["100k_static_wall"] / "checkpoint_best_val.pt")
    m_gl = load_ckpt(paths["100k_global"] / "checkpoint_best_val.pt")
    out["sec6d"] = eval_sec6d_sw_vs_gl(m_sw, m_gl, te_d58_sp)
    del m_sw, m_gl
    torch.cuda.empty_cache()

    (PART_DIR / f"seed_{seed}.json").write_text(json.dumps(out, indent=2))
    print(f"[hash2 s{seed}] Saved part in {time.time() - t0:.1f}s!", flush=True)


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
        "per_seed": {str(s): {"conditions": p["conditions"], "sec6d": p["sec6d"]} for s, p in zip(SEEDS, parts)},
        "summary": agg_dict([p["conditions"] for p in parts]),
        "sec6d_summary": agg_dict([p["sec6d"] for p in parts]),
    }
    OUT_JSON.write_text(json.dumps(merged, indent=2))
    print(f"Merged -> {OUT_JSON}")
    print("\n=== HASH2-16 2D MAZE FULL 3-SEED BENCHMARK SUMMARY (n=4096) ===")
    print(f"{'Condition':24s} | {'test_id':>11s} | {'ood_d50':>11s} | {'ood_d58':>11s} | {'19x19':>11s}")
    for cname, cd in merged["summary"].items():
        b = cd["bench"]
        f = lambda k: f"{b[k]['mean']:5.1f}±{b[k]['std']:4.1f}"
        print(f"{cname:24s} | {f('test_id'):>11s} | {f('test_ood_d50'):>11s} | {f('test_ood_d58'):>11s} | {f('zeroshot_19x19'):>11s}")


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
