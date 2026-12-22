#!/usr/bin/env python3
"""Train Pure 1D Causal QA Maze-LM (ASCII Maze Prompt -> Shortest Path Answer) with frequent validation."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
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
    COORD_IGNORE_U8,
    MAX_COORD,
    PAD_ID,
    QAMazeLM,
    QAMazeLMConfig,
    convert_maze_split_to_qa,
    count_parameters,
    evaluate_qa_rollout,
    evaluate_qa_teacher_forced,
    vocab_size_for_format,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    prog = min(max((step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def main() -> None:
    p = argparse.ArgumentParser(description="Train Pure 1D Causal QA Maze-LM on 15x15 mazes.")
    p.add_argument("--arch", type=str, required=True, help="ouro-LxK | basisM-N | hashM-N | hhashM-N | deep-N")
    p.add_argument("--prompt_format", type=str, default="ascii", choices=["ascii", "obs225"])
    p.add_argument(
        "--answer_format",
        type=str,
        default="action",
        choices=["action", "coord_cot"],
        help="action = U/D/L/R only; coord_cot = explicit (r, c) state CoT before every action & <EOS>",
    )
    p.add_argument(
        "--aux_coord_weight",
        type=float,
        default=0.0,
        help="Training-only auxiliary (r, c) coordinate head loss weight on action tokens (0.0 = disabled, zero extra tokens).",
    )
    p.add_argument("--rope_mode", type=str, default="1d", choices=["1d", "rct3d", "none"])
    p.add_argument("--wall_mode", type=str, default="global", choices=["global", "static_wall", "no_wall_kv"])
    p.add_argument(
        "--ans_rope_gap_max",
        type=int,
        default=0,
        help="Training-only per-sample random RoPE position gap in [0, gap_max] inserted before <SEP> (1d rope only).",
    )
    p.add_argument("--dataset_path", type=str, default="data/maze15_master_100k.pt")
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--train_size", type=int, default=100000)
    p.add_argument("--val_tf_n", type=int, default=2048)
    p.add_argument("--val_rollout_n", type=int, default=512)
    p.add_argument("--test_n", type=int, default=2048)
    p.add_argument("--total_steps", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_interval", type=int, default=500)
    p.add_argument("--eval_interval", type=int, default=1000)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--layer_shuffle", action="store_true")
    p.add_argument("--layer_shuffle_mode", type=str, default="chunk", choices=["chunk", "within_stage", "comp_loop2"])
    p.add_argument("--layer_shuffle_group", type=int, default=1)
    p.add_argument("--bus_dim", type=int, default=0, help="Optional shared narrow residual bus width (0 = disabled)")
    p.add_argument(
        "--deep_sup_mode",
        type=str,
        default="none",
        choices=["none", "random_exit", "all_layers"],
        help="Training-only intermediate-layer next-token CE supervision (shared norm+lm_head, zero extra params).",
    )
    p.add_argument(
        "--deep_sup_layers",
        type=str,
        default="6,8,10,12,14",
        help="Comma-separated 1-indexed intermediate layers for --deep_sup_mode (final L16 is always included).",
    )
    p.add_argument(
        "--deep_sup_weight",
        type=float,
        default=0.5,
        help="Weight w on intermediate supervision loss: (1-w)*L_final + w*L_deep_sup.",
    )
    p.add_argument(
        "--weight_tie_lambda",
        type=float,
        default=0.0,
        help="Soft weight tying penalty gamma * (1/L) * sum_l ||W_l - W_bar||_F^2 across untied layers (0 = disabled).",
    )
    p.add_argument(
        "--hhash_balanced",
        action="store_true",
        help="Block-stratified balanced bucket assignment for hhash (max consecutive gap <= M).",
    )
    p.add_argument("--no_final_test", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.ans_rope_gap_max < 0:
        raise ValueError(f"--ans_rope_gap_max must be >= 0, got {args.ans_rope_gap_max}")
    if args.ans_rope_gap_max > 0 and args.rope_mode != "1d":
        raise ValueError("--ans_rope_gap_max > 0 requires --rope_mode 1d")
    if args.aux_coord_weight < 0:
        raise ValueError(f"--aux_coord_weight must be >= 0, got {args.aux_coord_weight}")
    if args.aux_coord_weight > 0 and args.answer_format != "action":
        raise ValueError("--aux_coord_weight > 0 requires --answer_format action")
    use_aux_coord = args.aux_coord_weight > 0.0
    use_deep_sup = args.deep_sup_mode != "none"
    deep_sup_layers: tuple[int, ...] = (
        tuple(sorted(int(s.strip()) for s in args.deep_sup_layers.split(",") if s.strip())) if use_deep_sup else ()
    )
    if use_deep_sup and not (0.0 < args.deep_sup_weight <= 1.0):
        raise ValueError(f"--deep_sup_weight must be in (0, 1], got {args.deep_sup_weight}")
    if use_deep_sup and use_aux_coord:
        raise ValueError("Cannot combine --deep_sup_mode with --aux_coord_weight > 0")

    seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 15x15 master bank & convert to pure 1D QA sequences
    t_load = time.perf_counter()
    splits, _ = load_maze_dataset(args.dataset_path)
    tr_raw = splits["train"].slice(args.train_size)
    va_raw = splits["val_id"].slice(max(args.val_tf_n, args.val_rollout_n))
    g = tr_raw.grid_size

    tr_qa = convert_maze_split_to_qa(
        tr_raw.tokens,
        tr_raw.targets,
        tr_raw.path_lengths,
        g,
        prompt_format=args.prompt_format,
        answer_format=args.answer_format,
        include_coords=use_aux_coord,
    )
    va_qa = convert_maze_split_to_qa(
        va_raw.tokens,
        va_raw.targets,
        va_raw.path_lengths,
        g,
        max_seq_len=tr_qa["seqs"].shape[1],
        prompt_format=args.prompt_format,
        answer_format=args.answer_format,
        include_coords=use_aux_coord,
    )
    plen = tr_qa["prompt_len"]
    seq_len = tr_qa["seqs"].shape[1]
    vocab_size = vocab_size_for_format(args.prompt_format, args.answer_format)
    print(
        f"Converted QA dataset ({args.prompt_format}/{args.answer_format}, aux_w={args.aux_coord_weight}, vocab={vocab_size}) in {time.perf_counter()-t_load:.1f}s | "
        f"train={len(tr_qa['seqs']):,} val={len(va_qa['seqs']):,} | prompt_len={plen} seq_len={seq_len}",
        flush=True,
    )

    # GPU-resident train sequences (~28 MB for 100k, ~292 MB for 1M)
    tr_seqs_gpu = tr_qa["seqs"].to(device, non_blocking=True)
    tr_cr_gpu = tr_qa["coord_rows"].to(device, non_blocking=True) if use_aux_coord else None
    tr_cc_gpu = tr_qa["coord_cols"].to(device, non_blocking=True) if use_aux_coord else None
    n_train = len(tr_seqs_gpu)
    gen_rng = torch.Generator(device=device).manual_seed(args.seed)

    # 2. Build model
    mcfg = QAMazeLMConfig(
        arch=args.arch,
        dim=args.dim,
        n_heads=args.n_heads,
        vocab_size=vocab_size,
        prompt_format=args.prompt_format,
        answer_format=args.answer_format,
        aux_coord_head=use_aux_coord,
        rope_mode=args.rope_mode,
        wall_mode=args.wall_mode,
        default_grid_size=g,
        layer_shuffle=args.layer_shuffle,
        layer_shuffle_mode=args.layer_shuffle_mode,
        layer_shuffle_group=args.layer_shuffle_group,
        bus_dim=args.bus_dim,
        hhash_balanced=args.hhash_balanced,
        max_seq_len=max(640 if args.answer_format == "coord_cot" else 512, seq_len + args.ans_rope_gap_max + 96),
    )
    base_model = QAMazeLM(mcfg).to(device)
    n_params = count_parameters(base_model)
    (save_dir / "model_config.json").write_text(json.dumps(mcfg.to_dict(), indent=2))
    (save_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))

    model: torch.nn.Module = torch.compile(base_model) if (not args.no_compile and device.type == "cuda") else base_model

    decay_p, no_decay_p = [], []
    for name, param in base_model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name:
            no_decay_p.append(param)
        else:
            decay_p.append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    print(
        f"=== Pure 1D Causal QA Maze-LM | arch={mcfg.arch} fmt={mcfg.prompt_format}/{mcfg.answer_format} "
        f"aux_w={args.aux_coord_weight} deep_sup={args.deep_sup_mode}({deep_sup_layers},w={args.deep_sup_weight}) "
        f"rope={mcfg.rope_mode} wall={mcfg.wall_mode} "
        f"gap_max={args.ans_rope_gap_max} D_eff={mcfg.effective_depth} params={n_params/1e6:.3f}M | "
        f"bs={args.batch_size} steps={args.total_steps} eval_every={args.eval_interval} ===",
        flush=True,
    )

    metrics_path = save_dir / "metrics.jsonl"
    best_val_loss = float("inf")
    best_rollout_exact = -1.0
    best_loss_step = 0
    best_exact_step = 0

    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    t_start = time.perf_counter()
    t_log = t_start
    steps_since_log = 0

    # Precompute base 1D positions and answer mask for optional per-sample prompt->answer RoPE gap offset
    base_pos_in = torch.arange(seq_len - 1, device=device, dtype=torch.long).unsqueeze(0)  # (1, T_in)
    ans_pos_mask = (base_pos_in >= (plen - 1)).to(torch.long)  # 0 on prompt [0..plen-2], 1 on <SEP> & answers [plen-1..]

    model.train()
    for step in range(1, args.total_steps + 1):
        lr_now = cosine_lr(step, args.total_steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        idx = torch.randint(0, n_train, (args.batch_size,), generator=gen_rng, device=device)
        sb = tr_seqs_gpu[idx].long()
        x_in = sb[:, :-1]
        y_tgt = sb[:, 1:].clone()
        y_tgt[:, : plen - 1] = -100
        y_tgt[y_tgt == PAD_ID] = -100

        if args.ans_rope_gap_max > 0:
            gaps = torch.randint(0, args.ans_rope_gap_max + 1, (args.batch_size, 1), generator=gen_rng, device=device)
            pos_ids: torch.Tensor | None = base_pos_in + gaps * ans_pos_mask
        else:
            pos_ids = None

        optimizer.zero_grad(set_to_none=True)
        with ctx:
            if use_aux_coord:
                assert tr_cr_gpu is not None and tr_cc_gpu is not None
                logits, r_logits, c_logits = (
                    model(x_in, pos_ids=pos_ids, return_aux=True) if pos_ids is not None else model(x_in, return_aux=True)
                )
                act_loss = F.cross_entropy(logits.reshape(-1, vocab_size), y_tgt.reshape(-1), ignore_index=-100)
                r_tgt = tr_cr_gpu[idx, 1:].long()
                c_tgt = tr_cc_gpu[idx, 1:].long()
                r_tgt[r_tgt == COORD_IGNORE_U8] = -100
                c_tgt[c_tgt == COORD_IGNORE_U8] = -100
                coord_loss = 0.5 * (
                    F.cross_entropy(r_logits.reshape(-1, MAX_COORD), r_tgt.reshape(-1), ignore_index=-100)
                    + F.cross_entropy(c_logits.reshape(-1, MAX_COORD), c_tgt.reshape(-1), ignore_index=-100)
                )
                loss = act_loss + args.aux_coord_weight * coord_loss
            elif use_deep_sup:
                logits, exit_hs = (
                    model(x_in, pos_ids=pos_ids, return_exit_layers=deep_sup_layers)
                    if pos_ids is not None
                    else model(x_in, return_exit_layers=deep_sup_layers)
                )
                y_flat = y_tgt.reshape(-1)
                loss_final = F.cross_entropy(logits.reshape(-1, vocab_size), y_flat, ignore_index=-100)
                if args.deep_sup_mode == "random_exit":
                    # Uniform over intermediate layers + final layer (e.g. {6,8,10,12,14,16})
                    pick = int(torch.randint(0, len(exit_hs) + 1, (1,), generator=gen_rng, device=device).item())
                    if pick < len(exit_hs):
                        aux_logits = base_model.lm_head(base_model.norm(exit_hs[pick]))
                        loss_aux = F.cross_entropy(aux_logits.reshape(-1, vocab_size), y_flat, ignore_index=-100)
                    else:
                        loss_aux = loss_final
                else:
                    # all_layers: average CE across all intermediate exit layers
                    loss_aux = sum(
                        F.cross_entropy(
                            base_model.lm_head(base_model.norm(eh)).reshape(-1, vocab_size),
                            y_flat,
                            ignore_index=-100,
                        )
                        for eh in exit_hs
                    ) / len(exit_hs)
                loss = (1.0 - args.deep_sup_weight) * loss_final + args.deep_sup_weight * loss_aux
            else:
                logits = model(x_in, pos_ids=pos_ids) if pos_ids is not None else model(x_in)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), y_tgt.reshape(-1), ignore_index=-100)
            if args.weight_tie_lambda > 0.0 and len(base_model.layers) > 1:
                tie_pen = torch.zeros((), device=device, dtype=torch.float32)
                layer_params = [list(blk.parameters()) for blk in base_model.layers]
                n_l = len(layer_params)
                for p_group in zip(*layer_params):
                    stacked = torch.stack([p.float() for p in p_group], dim=0)
                    diff = stacked - stacked.mean(dim=0, keepdim=True)
                    tie_pen = tie_pen + (diff * diff).sum() / n_l
                loss = loss + args.weight_tie_lambda * tie_pen
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip) if args.grad_clip > 0 else None
        optimizer.step()
        steps_since_log += 1

        if step == 1 or step % args.log_interval == 0 or step == args.total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            sps = steps_since_log / max(1e-6, now - t_log) if step > 1 else 0.0
            print(
                f"step={step:6d}  loss={float(loss.detach()):.4f}  gnorm={float(gn):.3f}  "
                f"lr={lr_now:.2e}  sps={sps:5.1f}  elapsed={(now-t_start)/60:.1f}m",
                flush=True,
            )
            t_log = now
            steps_since_log = 0

        if step % args.eval_interval == 0 or step == args.total_steps:
            tf_m = evaluate_qa_teacher_forced(model, va_qa, device, n_eval=args.val_tf_n, use_bf16=use_bf16)
            ro_m = evaluate_qa_rollout(base_model, va_qa, device, n_eval=args.val_rollout_n, use_bf16=use_bf16)
            if "tf_coord_acc" in tf_m:
                extra_tf = f" (coord={tf_m['tf_coord_acc']:.1f}% act={tf_m['tf_act_acc']:.1f}%)"
            elif "tf_aux_coord_acc" in tf_m:
                extra_tf = f" (aux_c={tf_m['tf_aux_coord_acc']:.1f}% aux_l={tf_m['val_aux_coord_loss']:.4f})"
            else:
                extra_tf = ""
            if "rollout_coord_acc" in ro_m:
                extra_ro = f" coord={ro_m['rollout_coord_acc']:.1f}%({ro_m['rollout_coord_exact']:.1f}%)"
            elif "rollout_aux_coord_acc" in ro_m:
                extra_ro = f" aux_c={ro_m['rollout_aux_coord_acc']:.1f}%({ro_m['rollout_aux_coord_exact']:.1f}%)"
            else:
                extra_ro = ""
            print(
                f"  [VAL step={step:5d}] ans_loss={tf_m['val_ans_loss']:.4f} tf_tok={tf_m['tf_tok_acc']:.1f}%{extra_tf} "
                f"1st={tf_m['first_step_acc']:.1f}% | ROLLOUT(n={ro_m['n']}): "
                f"exact={ro_m['exact_shortest']:.1f}% reach={ro_m['valid_reach']:.1f}% "
                f"detour={ro_m['valid_suboptimal']:.1f}% wall={ro_m['wall_hit']:.1f}% "
                f"stop={ro_m['wrong_stop']:.1f}% tout={ro_m['timeout']:.1f}%{extra_ro}",
                flush=True,
            )
            with metrics_path.open("a") as mf:
                mf.write(json.dumps({"step": step, "tf": tf_m, "rollout": ro_m}) + "\n")

            if tf_m["val_ans_loss"] < best_val_loss:
                best_val_loss = tf_m["val_ans_loss"]
                best_loss_step = step
                torch.save(
                    {"step": step, "model": base_model.state_dict(), "model_config": mcfg.to_dict(), "tf": tf_m, "rollout": ro_m},
                    save_dir / "checkpoint_best_val.pt",
                )
            if ro_m["exact_shortest"] > best_rollout_exact:
                best_rollout_exact = ro_m["exact_shortest"]
                best_exact_step = step
                torch.save(
                    {"step": step, "model": base_model.state_dict(), "model_config": mcfg.to_dict(), "tf": tf_m, "rollout": ro_m},
                    save_dir / "checkpoint_best_exact.pt",
                )

    torch.save({"step": args.total_steps, "model": base_model.state_dict(), "model_config": mcfg.to_dict()}, save_dir / "checkpoint_last.pt")

    # 3. Full blind test evaluation on best_val checkpoint
    summary: dict[str, Any] = {
        "arch": mcfg.arch,
        "prompt_format": args.prompt_format,
        "answer_format": args.answer_format,
        "aux_coord_weight": args.aux_coord_weight,
        "rope_mode": args.rope_mode,
        "wall_mode": args.wall_mode,
        "ans_rope_gap_max": args.ans_rope_gap_max,
        "vocab_size": vocab_size,
        "prompt_len": plen,
        "params": n_params,
        "best_loss_step": best_loss_step,
        "best_val_ans_loss": best_val_loss,
        "best_exact_step": best_exact_step,
        "best_val_rollout_exact": best_rollout_exact,
        "total_minutes": round((time.perf_counter() - t_start) / 60.0, 2),
        "test": {},
        "k_sweep_ood50": {},
    }

    if not args.no_final_test:
        ck = torch.load(save_dir / "checkpoint_best_val.pt", map_location=device, weights_only=False)
        base_model.load_state_dict(ck["model"])
        base_model.eval()
        test_names = [
            "test_id", "test_easy", "test_mid", "test_hard", "test_extreme",
            "test_ood_d46", "test_ood_d50", "test_ood_d54", "test_ood_d58",
            "test_tree_id", "test_tree_ood_d50",
        ]
        if "zeroshot_19x19" in splits:
            test_names.append("zeroshot_19x19")
        print(f"\n=== Blind Test Eval @ best_val_loss step={best_loss_step} (n={args.test_n}) ===", flush=True)
        for tn in test_names:
            sp_raw = splits[tn].slice(args.test_n)
            sp_qa = convert_maze_split_to_qa(
                sp_raw.tokens,
                sp_raw.targets,
                sp_raw.path_lengths,
                sp_raw.grid_size,
                prompt_format=args.prompt_format,
                answer_format=args.answer_format,
                include_coords=use_aux_coord,
            )
            tf_t = evaluate_qa_teacher_forced(base_model, sp_qa, device, n_eval=args.test_n, use_bf16=use_bf16)
            ro_t = evaluate_qa_rollout(base_model, sp_qa, device, n_eval=args.test_n, use_bf16=use_bf16)
            summary["test"][tn] = {"tf": tf_t, "rollout": ro_t}
            if "rollout_coord_acc" in ro_t:
                extra_ro = f" coord={ro_t['rollout_coord_acc']:5.1f}%"
            elif "rollout_aux_coord_acc" in ro_t:
                extra_ro = f" aux_c={ro_t['rollout_aux_coord_acc']:5.1f}%"
            else:
                extra_ro = ""
            print(
                f"  {tn:18s}: exact={ro_t['exact_shortest']:5.1f}% reach={ro_t['valid_reach']:5.1f}% "
                f"wall={ro_t['wall_hit']:4.1f}% stop={ro_t['wrong_stop']:4.1f}% tout={ro_t['timeout']:4.1f}%{extra_ro} "
                f"| loss={tf_t['val_ans_loss']:.4f} 1st={tf_t['first_step_acc']:5.1f}%",
                flush=True,
            )

        if base_model.mtype == "looped":
            sp50_raw = splits["test_ood_d50"].slice(args.test_n)
            sp50_qa = convert_maze_split_to_qa(
                sp50_raw.tokens,
                sp50_raw.targets,
                sp50_raw.path_lengths,
                sp50_raw.grid_size,
                prompt_format=args.prompt_format,
                answer_format=args.answer_format,
            )
            for deff in (16, 20, 24, 32):
                k_use = deff // base_model.n_phys_layers
                ro_k = evaluate_qa_rollout(base_model, sp50_qa, device, n_eval=args.test_n, use_bf16=use_bf16, K=k_use)
                summary["k_sweep_ood50"][str(deff)] = ro_k
                print(f"  K-sweep ood_d50 D{deff}: exact={ro_k['exact_shortest']:.1f}% reach={ro_k['valid_reach']:.1f}% wall={ro_k['wall_hit']:.1f}%", flush=True)

        (save_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Done in {summary['total_minutes']:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
