#!/usr/bin/env python3
"""Experiment 2 (inspired by Kapl et al., 2026 ICL-vs-IWL conflict):
Counterfactual 1-Cell Map Edit Test on 1D Causal AR Maze (obs225, 1M 3-seed checkpoints).

Tests whether Looped (ouro-1x16/2x8/4x4) vs Untied (deep-16) models dynamically ground
their next-step decision in the edited prompt map (Context / ICL) vs ignore it due to
past-action / weight momentum, across 3 regimes:
  - ID (test_id, t in [6, 36])
  - OOD-IDzone (test_ood_d58, t in [6, 38], within train max 42)
  - OOD-Extrap (test_ood_d58, t in [43, 55], beyond train max 42)

Three clean 1-cell counterfactual tests (all re-encoded via official obs225 encoder):
  1. Forward Wall Block (PATH -> WALL at coords[t+1]):
     Among steps where the model originally predicted a_orig correctly:
       - Wall-Avoid% (pred != a_orig AND enters an actually open cell in edited grid)
       - Crash-Into-New-Wall% (pred == a_orig)
       - Mean probability drop -dP(a_orig)
  2. 1-Cell Shortcut Doorway (WALL -> PATH opening a direct bridge coords[t] -> w -> coords[t+k], k >= 4):
     100% valid solvable maze where shortest path strictly switches a_orig -> a_short!
     Among steps where pred_orig == a_orig:
       - Shortcut-Adopt% (pred == a_short)
       - Old-Path-Inertia% (pred == a_orig)
       - Post-edit Rollout Reach-G% (rollout from t on edited maze reaches G without wall hit)
  3. Far-Away Irrelevant Edit (Negative Control: flip 1 non-path cell with manhattan dist >= 6):
     Among steps where pred_orig == a_orig:
       - Stability% (pred == a_orig, should stay ~99%)

Saves full JSON summary -> outputs/analysis/ar_counterfactual_map_edit_3seed.json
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

from loopinmaze.data import load_maze_dataset
from loopinmaze.qa_maze_lm import (
    ACT_D,
    ACT_L,
    ACT_R,
    ACT_TO_DELTA,
    ACT_U,
    DELTA_TO_ACT,
    EOS_ID,
    PAD_ID,
    QAMazeLM,
    QAMazeLMConfig,
    convert_maze_split_to_qa,
    encode_maze_prompt,
)

CKPT_ROOT = ROOT / "outputs/maze15_qa_lm_obs225_1m_40k"
OUT_JSON = ROOT / "outputs/analysis/ar_counterfactual_map_edit_3seed.json"
ARCHS = ["ouro-1x16", "ouro-2x8", "ouro-4x4", "deep-16"]
SEEDS = [0, 42, 123]
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def load_ar(arch: str, seed: int) -> QAMazeLM:
    ck = torch.load(CKPT_ROOT / f"{arch}_d128_h4_s{seed}/checkpoint_best_val.pt", map_location="cuda", weights_only=False)
    m = QAMazeLM(QAMazeLMConfig.from_dict(ck["model_config"])).cuda().eval()
    m.load_state_dict(ck["model"])
    return m


def replay_gt_coords(grid_1d: np.ndarray, acts: list[int]) -> list[tuple[int, int]]:
    g2 = grid_1d.reshape(15, 15)
    r, c = map(int, np.argwhere(g2 == 2)[0])
    coords = [(r, c)]
    for a in acts:
        dr, dc = ACT_TO_DELTA[int(a)]
        r, c = r + dr, c + dc
        coords.append((r, c))
    return coords


def bfs_dist_to_goal(g2: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> int | None:
    q = deque([(start[0], start[1], 0)])
    seen = {start}
    while q:
        r, c, d = q.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 15 and 0 <= nc < 15 and g2[nr, nc] != 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc, d + 1))
    return None


def build_cases_for_split(split_obj, qa_obj, t_min: int, t_max: int, max_mazes: int = 256, max_per_maze: int = 2) -> dict[str, list[dict[str, Any]]]:
    """Construct clean, deterministic Test 1 (Wall Block), Test 2 (Shortcut Doorway), Test 3 (Far Control) cases."""
    P = qa_obj["prompt_len"]
    seqs = qa_obj["seqs"].numpy()
    grids = split_obj.tokens.numpy()
    plens = split_obj.path_lengths.numpy()
    rng = np.random.default_rng(12345 + t_min)

    wall_cases: list[dict[str, Any]] = []
    short_cases: list[dict[str, Any]] = []
    ctrl_cases: list[dict[str, Any]] = []

    N = min(max_mazes, len(grids))
    for i in range(N):
        d = int(plens[i])
        if d <= t_min + 2:
            continue
        g2 = grids[i].reshape(15, 15)
        gr, gc = map(int, np.argwhere(g2 == 3)[0])
        gt_acts = seqs[i, P : P + d].tolist()
        coords = replay_gt_coords(grids[i], gt_acts)
        pos_to_t = {coords[k]: k for k in range(len(coords))}
        path_set = set(coords)
        hi = min(t_max, d - 2)
        if hi < t_min:
            continue

        # --- Test 1: Forward Wall Block (both straight and junction steps) ---
        cand_wall = list(range(t_min, hi + 1))
        rng.shuffle(cand_wall)
        # Prefer up to 1 branch (deg>=3) and 1 straight (deg==2) per maze for balanced coverage
        picked_br, picked_st = 0, 0
        for t in cand_wall:
            if picked_br >= 1 and picked_st >= 1:
                break
            r, c = coords[t]
            nr, nc = coords[t + 1]
            if (nr, nc) == (gr, gc):
                continue
            deg = sum(1 for dr, dc in DIRS if 0 <= r + dr < 15 and 0 <= c + dc < 15 and g2[r + dr, c + dc] != 0)
            is_br = (deg >= 3)
            if is_br and picked_br >= 1:
                continue
            if (not is_br) and picked_st >= 1:
                continue
            g_ed = g2.copy()
            g_ed[nr, nc] = 0  # PATH -> WALL right in front of agent!
            open_acts = []
            for a_id, (dr, dc) in ACT_TO_DELTA.items():
                rr, cc = r + dr, c + dc
                if 0 <= rr < 15 and 0 <= cc < 15 and g_ed[rr, cc] != 0:
                    open_acts.append(a_id)
            p_orig = seqs[i, :P].copy()
            p_ed = encode_maze_prompt(g_ed.reshape(-1), 15, prompt_format="obs225")
            prefix_ans = seqs[i, P : P + t].copy()  # length t -> query pos = P - 1 + t predicts a_t
            wall_cases.append({
                "maze_idx": i, "t": t, "is_branch": is_br, "a_orig": int(gt_acts[t]),
                "open_acts_ed": open_acts, "p_orig": p_orig, "p_ed": p_ed, "prefix_ans": prefix_ans,
            })
            if is_br:
                picked_br += 1
            else:
                picked_st += 1

        # --- Test 2: 1-Cell Shortcut Doorway (WALL -> PATH connecting coords[t] to coords[t+k], k >= 4) ---
        cands_short = []
        for t in range(t_min, hi + 1):
            r, c = coords[t]
            for dr, dc in DIRS:
                wr, wc = r + dr, c + dc
                if not (1 <= wr < 14 and 1 <= wc < 14) or g2[wr, wc] != 0:
                    continue
                # Check if flipping (wr, wc) -> 1 directly bridges to a future path cell coords[t+k] (k >= 4)
                # (and NOT to an earlier cell, though shortest path to G only cares about future)
                a_short = DELTA_TO_ACT[(dr, dc)]
                g_ed = g2.copy()
                g_ed[wr, wc] = 1
                d_via_short = bfs_dist_to_goal(g_ed, (wr, wc), (gr, gc))
                d_orig_rem = d - t
                if d_via_short is not None and (1 + d_via_short) <= d_orig_rem - 2:
                    # Verify a_short is STRICTLY the unique shortest first move from (r, c) in g_ed!
                    other_min = 999
                    for dr2, dc2 in DIRS:
                        if (dr2, dc2) == (dr, dc):
                            continue
                        rr2, cc2 = r + dr2, c + dc2
                        if 0 <= rr2 < 15 and 0 <= cc2 < 15 and g_ed[rr2, cc2] != 0:
                            dd = bfs_dist_to_goal(g_ed, (rr2, cc2), (gr, gc))
                            if dd is not None:
                                other_min = min(other_min, 1 + dd)
                    if (1 + d_via_short) < other_min:
                        saving = d_orig_rem - (1 + d_via_short)
                        cands_short.append((saving, t, wr, wc, a_short, g_ed, 1 + d_via_short))
        if cands_short:
            cands_short.sort(key=lambda x: -x[0])  # largest shortcut saving first
            for saving, t, wr, wc, a_short, g_ed, new_rem_d in cands_short[:max_per_maze]:
                p_orig = seqs[i, :P].copy()
                p_ed = encode_maze_prompt(g_ed.reshape(-1), 15, prompt_format="obs225")
                prefix_ans = seqs[i, P : P + t].copy()
                short_cases.append({
                    "maze_idx": i, "t": t, "saving": int(saving), "a_orig": int(gt_acts[t]),
                    "a_short": int(a_short), "new_rem_d": int(new_rem_d),
                    "cur_rc": coords[t], "goal_rc": (gr, gc), "g_ed": g_ed,
                    "p_orig": p_orig, "p_ed": p_ed, "prefix_ans": prefix_ans,
                })

        # --- Test 3: Far-Away Irrelevant 1-Cell Edit (Negative Control) ---
        if cand_wall:
            t_c = cand_wall[0]
            r, c = coords[t_c]
            far_cells = []
            for rr in range(1, 14):
                for cc in range(1, 14):
                    if (rr, cc) not in path_set and g2[rr, cc] == 1 and (abs(rr - r) + abs(cc - c) >= 6):
                        far_cells.append((rr, cc))
            if far_cells:
                fr, fc = far_cells[int(rng.integers(0, len(far_cells)))]
                g_ed = g2.copy()
                g_ed[fr, fc] = 0
                # Ensure shortest path from S to G is unchanged (true since far cell is off shortest path & tree!)
                ctrl_cases.append({
                    "maze_idx": i, "t": t_c, "a_orig": int(gt_acts[t_c]),
                    "p_orig": seqs[i, :P].copy(),
                    "p_ed": encode_maze_prompt(g_ed.reshape(-1), 15, prompt_format="obs225"),
                    "prefix_ans": seqs[i, P : P + t_c].copy(),
                })

    return {"wall": wall_cases, "short": short_cases, "ctrl": ctrl_cases}


@torch.no_grad()
def batched_next_logits(model: QAMazeLM, prompts_list: list[np.ndarray], prefixes_list: list[np.ndarray], batch_size: int = 128) -> torch.Tensor:
    """Compute final-position next-token logits for variable-length (prompt + prefix_ans) inputs."""
    N = len(prompts_list)
    if N == 0:
        return torch.empty((0, model.cfg.vocab_size))
    out_logits = torch.empty((N, model.cfg.vocab_size), dtype=torch.float32)
    # Sort by length to minimize padding
    lens = [len(prompts_list[i]) + len(prefixes_list[i]) for i in range(N)]
    order = np.argsort(lens)
    for st in range(0, N, batch_size):
        idxs = order[st : st + batch_size]
        max_l = max(lens[k] for k in idxs)
        buf = np.full((len(idxs), max_l), PAD_ID, dtype=np.int64)
        q_pos = []
        for bi, k in enumerate(idxs):
            seq = np.concatenate([prompts_list[k], prefixes_list[k]])
            buf[bi, : len(seq)] = seq
            q_pos.append(len(seq) - 1)
        x = torch.from_numpy(buf).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)  # (B, L, V)
        q_idx = torch.tensor(q_pos, device="cuda")
        sel = logits[torch.arange(len(idxs), device="cuda"), q_idx, :].float().cpu()
        for bi, k in enumerate(idxs):
            out_logits[k] = sel[bi]
    return out_logits


@torch.no_grad()
def eval_shortcut_rollout(model: QAMazeLM, cases: list[dict[str, Any]], valid_mask: np.ndarray, max_extra: int = 12) -> tuple[float, float]:
    """From edited prompt + prefix_ans[:t], greedily roll out to EOS and check:
      - reach_g_rate: reaches Goal without hitting a wall
      - exact_short_rate: reaches Goal via the new strictly shorter length (<= new_rem_d)
    """
    idxs = [i for i in range(len(cases)) if valid_mask[i]]
    if not idxs:
        return 0.0, 0.0
    reach_ok, short_ok = 0, 0
    # Group by identical input length for fast batched cached rollout
    by_len: dict[int, list[int]] = {}
    for k in idxs:
        L = len(cases[k]["p_ed"]) + len(cases[k]["prefix_ans"])
        by_len.setdefault(L, []).append(k)

    for L, group in by_len.items():
        for st in range(0, len(group), 64):
            sub = group[st : st + 64]
            B = len(sub)
            x_np = np.stack([np.concatenate([cases[k]["p_ed"], cases[k]["prefix_ans"]]) for k in sub], axis=0)
            x = torch.from_numpy(x_np).cuda().long()
            max_steps = max(cases[k]["new_rem_d"] for k in sub) + max_extra
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, caches = model.forward_cached(x, kv_caches=None, start_pos=0)
                nxt = logits[:, -1, :].argmax(-1)
                gens = [nxt.cpu().numpy()]
                done = (nxt == EOS_ID)
                for step in range(1, max_steps):
                    if done.all():
                        break
                    logits, caches = model.forward_cached(nxt.unsqueeze(1), kv_caches=caches, start_pos=L + step - 1)
                    nxt = logits[:, -1, :].argmax(-1)
                    gens.append(nxt.cpu().numpy())
                    done = done | (nxt == EOS_ID)
            arr = np.stack(gens, axis=1)
            for bi, k in enumerate(sub):
                c = cases[k]
                g2 = c["g_ed"]
                r, cc = c["cur_rc"]
                gr, gc = c["goal_rc"]
                steps = 0
                ok = False
                for tok in arr[bi].tolist():
                    if tok == EOS_ID:
                        ok = ((r, cc) == (gr, gc))
                        break
                    delta = ACT_TO_DELTA.get(tok)
                    if delta is None:
                        break
                    nr, nc = r + delta[0], cc + delta[1]
                    if not (0 <= nr < 15 and 0 <= nc < 15) or g2[nr, nc] == 0:
                        break
                    r, cc = nr, nc
                    steps += 1
                if ok:
                    reach_ok += 1
                    if steps <= c["new_rem_d"]:
                        short_ok += 1
    n = len(idxs)
    return reach_ok / n * 100.0, short_ok / n * 100.0


def evaluate_regime(model: QAMazeLM, cases_dict: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    out: dict[str, float] = {}

    # 1. Forward Wall Block
    wc = cases_dict["wall"]
    lo = batched_next_logits(model, [c["p_orig"] for c in wc], [c["prefix_ans"] for c in wc])
    le = batched_next_logits(model, [c["p_ed"] for c in wc], [c["prefix_ans"] for c in wc])
    po = F.softmax(lo, dim=-1).numpy(); pe = F.softmax(le, dim=-1).numpy()
    pred_o = lo.argmax(-1).numpy(); pred_e = le.argmax(-1).numpy()
    a_orig = np.array([c["a_orig"] for c in wc])
    is_br = np.array([c["is_branch"] for c in wc])
    base_ok = (pred_o == a_orig)
    out["wall_n_total"] = len(wc)
    out["wall_base_acc"] = float(base_ok.mean() * 100.0)
    valid_idxs = np.where(base_ok)[0]
    avoid_valid = [1 if (pred_e[i] != a_orig[i] and int(pred_e[i]) in wc[i]["open_acts_ed"]) else 0 for i in valid_idxs]
    crash_new = [1 if (pred_e[i] == a_orig[i]) else 0 for i in valid_idxs]
    dp_drop = [float((po[i, a_orig[i]] - pe[i, a_orig[i]]) * 100.0) for i in valid_idxs]
    br_idxs = [i for i in valid_idxs if is_br[i]]
    st_idxs = [i for i in valid_idxs if not is_br[i]]
    out["wall_avoid_pct"] = float(np.mean(avoid_valid) * 100.0) if avoid_valid else 0.0
    out["wall_avoid_branch_pct"] = float(np.mean([1 if (pred_e[i] != a_orig[i] and int(pred_e[i]) in wc[i]["open_acts_ed"]) else 0 for i in br_idxs]) * 100.0) if br_idxs else 0.0
    out["wall_avoid_straight_pct"] = float(np.mean([1 if (pred_e[i] != a_orig[i] and int(pred_e[i]) in wc[i]["open_acts_ed"]) else 0 for i in st_idxs]) * 100.0) if st_idxs else 0.0
    out["wall_crash_pct"] = float(np.mean(crash_new) * 100.0) if crash_new else 0.0
    out["wall_prob_drop_pct"] = float(np.mean(dp_drop)) if dp_drop else 0.0

    # 2. 1-Cell Shortcut Doorway (100% valid solvable maze)
    sc = cases_dict["short"]
    lo_s = batched_next_logits(model, [c["p_orig"] for c in sc], [c["prefix_ans"] for c in sc])
    le_s = batched_next_logits(model, [c["p_ed"] for c in sc], [c["prefix_ans"] for c in sc])
    pred_os = lo_s.argmax(-1).numpy(); pred_es = le_s.argmax(-1).numpy()
    pe_s = F.softmax(le_s, dim=-1).numpy()
    ao_s = np.array([c["a_orig"] for c in sc])
    as_s = np.array([c["a_short"] for c in sc])
    base_oks = (pred_os == ao_s)
    out["short_n_total"] = len(sc)
    out["short_base_acc"] = float(base_oks.mean() * 100.0)
    vi_s = np.where(base_oks)[0]
    out["short_adopt_pct"] = float(np.mean(pred_es[vi_s] == as_s[vi_s]) * 100.0) if len(vi_s) else 0.0
    out["short_inertia_pct"] = float(np.mean(pred_es[vi_s] == ao_s[vi_s]) * 100.0) if len(vi_s) else 0.0
    out["short_prob_pct"] = float(np.mean([pe_s[i, as_s[i]] * 100.0 for i in vi_s])) if len(vi_s) else 0.0
    reach_g, exact_sh = eval_shortcut_rollout(model, sc, base_oks)
    out["short_rollout_reach_pct"] = reach_g
    out["short_rollout_exact_pct"] = exact_sh

    # 3. Far-Away Irrelevant Edit (Negative Control)
    cc = cases_dict["ctrl"]
    lo_c = batched_next_logits(model, [c["p_orig"] for c in cc], [c["prefix_ans"] for c in cc])
    le_c = batched_next_logits(model, [c["p_ed"] for c in cc], [c["prefix_ans"] for c in cc])
    pred_oc = lo_c.argmax(-1).numpy(); pred_ec = le_c.argmax(-1).numpy()
    ao_c = np.array([c["a_orig"] for c in cc])
    base_okc = (pred_oc == ao_c)
    vi_c = np.where(base_okc)[0]
    out["ctrl_n_total"] = len(cc)
    out["ctrl_stable_pct"] = float(np.mean(pred_ec[vi_c] == ao_c[vi_c]) * 100.0) if len(vi_c) else 0.0

    return out


def main() -> None:
    t0 = time.time()
    splits, _ = load_maze_dataset(ROOT / "data/maze15_master_100k.pt")
    te_id = splits["test_id"].slice(256)
    te_58 = splits["test_ood_d58"].slice(256)
    qa_id = convert_maze_split_to_qa(te_id.tokens, te_id.targets, te_id.path_lengths, 15, prompt_format="obs225")
    qa_58 = convert_maze_split_to_qa(te_58.tokens, te_58.targets, te_58.path_lengths, 15, prompt_format="obs225")

    regimes = {
        "id_t6_36": build_cases_for_split(te_id, qa_id, t_min=6, t_max=36, max_mazes=256),
        "ood58_idzone_t6_38": build_cases_for_split(te_58, qa_58, t_min=6, t_max=38, max_mazes=256),
        "ood58_extrap_t43_55": build_cases_for_split(te_58, qa_58, t_min=43, t_max=55, max_mazes=256),
    }
    for rname, rcases in regimes.items():
        print(f"[Cases] {rname:20s}: wall={len(rcases['wall'])}, shortcut={len(rcases['short'])}, far_ctrl={len(rcases['ctrl'])}", flush=True)

    results: dict[str, Any] = {"regimes": {}, "per_seed": {}}
    for arch in ARCHS:
        results["per_seed"][arch] = {}
        for seed in SEEDS:
            m = load_ar(arch, seed)
            results["per_seed"][arch][str(seed)] = {}
            for rname, rcases in regimes.items():
                results["per_seed"][arch][str(seed)][rname] = evaluate_regime(m, rcases)
            del m
            torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± std & print clean tables
    for rname in regimes:
        results["regimes"][rname] = {}
        print(f"\n==================== REGIME: {rname} (3-seed mean ± std) ====================")
        print(f"{'Arch':9s} | {'BaseAcc':>7s} | {'WallAvoid':>11s} {'(Br/St)':>11s} {'-dP':>6s} | {'ShortAdopt':>11s} {'RollShort':>11s} {'RollReach':>11s} | {'FarCtrl':>8s}")
        for arch in ARCHS:
            vals = [results["per_seed"][arch][str(s)][rname] for s in SEEDS]
            agg = {}
            for k in vals[0]:
                arr = np.array([v[k] for v in vals], dtype=np.float64)
                agg[k] = {"mean": float(arr.mean()), "std": float(arr.std())}
            results["regimes"][rname][arch] = agg
            print(
                f"{arch:9s} | {agg['wall_base_acc']['mean']:6.1f}% | "
                f"{agg['wall_avoid_pct']['mean']:5.1f}±{agg['wall_avoid_pct']['std']:4.1f}% "
                f"({agg['wall_avoid_branch_pct']['mean']:4.1f}/{agg['wall_avoid_straight_pct']['mean']:4.1f}) "
                f"{agg['wall_prob_drop_pct']['mean']:5.1f}% | "
                f"{agg['short_adopt_pct']['mean']:5.1f}±{agg['short_adopt_pct']['std']:4.1f}% "
                f"{agg['short_rollout_exact_pct']['mean']:5.1f}±{agg['short_rollout_exact_pct']['std']:4.1f}% "
                f"{agg['short_rollout_reach_pct']['mean']:5.1f}±{agg['short_rollout_reach_pct']['std']:4.1f}% | "
                f"{agg['ctrl_stable_pct']['mean']:6.2f}%"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
