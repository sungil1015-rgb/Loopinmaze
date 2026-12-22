"""High-throughput bf16 + torch.compile + GPU-resident training engine for LoopInMaze."""
from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig, TrainConfig
from .data import GPUMazeBatcher, MazeSplit, load_maze_dataset
from .eval_utils import evaluate_split
from .model import LoopedMazeTransformer, build_model, count_parameters


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float) -> float:
    if step <= warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _fmt_conn(c: float | None, precision: int = 1) -> str:
    return f"{c:.{precision}f}" if c is not None else "n/a"


def unwrap_model(m: nn.Module) -> nn.Module:
    return getattr(m, "_orig_mod", m)


def train(model_cfg: ModelConfig, train_cfg: TrainConfig) -> dict[str, Any]:
    seed_all(train_cfg.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    device = torch.device(train_cfg.device if (train_cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (train_cfg.precision == "bf16") and (device.type == "cuda")

    save_dir = Path(train_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & infer vocab/class counts cleanly if present in metadata
    splits, meta = load_maze_dataset(train_cfg.dataset_path)
    if "vocab_size" in meta:
        model_cfg.vocab_size = int(meta["vocab_size"])
    if "num_classes" in meta:
        model_cfg.num_classes = int(meta["num_classes"])

    train_split: MazeSplit = splits["train"]
    if train_cfg.train_size is not None:
        train_split = train_split.slice(train_cfg.train_size)
    val_split: MazeSplit = splits["val_id"].slice(train_cfg.val_size)
    test_splits = {k: v for k, v in splits.items() if k.startswith("test")}

    # 2. Build model & optional torch.compile
    base_model = build_model(model_cfg).to(device)
    n_params = count_parameters(base_model)
    is_looped = isinstance(base_model, LoopedMazeTransformer)

    (save_dir / "model_config.json").write_text(json.dumps(model_cfg.to_dict(), indent=2))
    (save_dir / "train_config.json").write_text(json.dumps(train_cfg.to_dict(), indent=2))

    model: nn.Module = torch.compile(base_model) if (train_cfg.compile_model and device.type == "cuda") else base_model

    # Fused AdamW with clean parameter grouping (no weight decay on 1D norms / Basis alpha scalars)
    use_fused = device.type == "cuda"
    if train_cfg.no_alpha_wd:
        decay_params, no_decay_params = [], []
        for name, p in base_model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or name.endswith(".alpha") or "norm" in name:
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        param_groups = [
            {"params": decay_params, "weight_decay": train_cfg.wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
    else:
        param_groups = [{"params": list(base_model.parameters()), "weight_decay": train_cfg.wd}]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=train_cfg.lr,
        betas=(0.9, 0.95),
        fused=use_fused,
    )

    batcher = GPUMazeBatcher(
        train_split,
        device=device,
        gpu_resident=train_cfg.gpu_resident_data,
        d4_aug=train_cfg.train_d4_aug,
        seed=train_cfg.seed,
    )
    rng = random.Random(train_cfg.seed + 1337)
    num_classes = model_cfg.num_classes

    print(
        f"=== LoopInMaze | arch={model_cfg.arch} dim={model_cfg.dim} h={model_cfg.n_heads} "
        f"D_eff={model_cfg.effective_depth} params={n_params/1e6:.3f}M | "
        f"train={len(train_split):,} gpu_data={batcher.gpu_resident} compile={train_cfg.compile_model} "
        f"fused_adam={use_fused} bs={train_cfg.batch_size} ===",
        flush=True,
    )

    metrics_path = save_dir / "metrics.jsonl"
    best_val_key = (-1.0, -1.0, float("-inf"))  # (exact, f1, -loss)
    best_step = 0
    t_start = time.perf_counter()
    t_log = t_start
    steps_since_log = 0
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    model.train()
    for step in range(1, train_cfg.total_steps + 1):
        lr_now = cosine_lr(step, train_cfg.total_steps, train_cfg.warmup_steps, train_cfg.lr, train_cfg.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        x, y = batcher.sample(train_cfg.batch_size)
        y_loss = (
            torch.where(x == 0, torch.full_like(y, train_cfg.wall_loss_target), y)
            if train_cfg.wall_loss_target >= 0
            else y
        )
        optimizer.zero_grad(set_to_none=True)

        with ctx:
            if is_looped:
                k_max = base_model.K_max
                if train_cfg.loop_loss_mode == "final":
                    logits = model(x, K=k_max)
                    loss = F.cross_entropy(logits.reshape(-1, num_classes), y_loss.reshape(-1), ignore_index=-100)
                elif train_cfg.loop_loss_mode == "random_depth":
                    k_step = rng.randint(train_cfg.loop_min_k, k_max)
                    logits = model(x, K=k_step)
                    loss = F.cross_entropy(logits.reshape(-1, num_classes), y_loss.reshape(-1), ignore_index=-100)
                elif train_cfg.loop_loss_mode == "multistep":
                    _, all_logits = model(x, K=k_max, return_all_iterations=True)
                    denom = k_max * (k_max + 1) / 2.0
                    loss = sum(
                        ((t + 1) / denom) * F.cross_entropy(lg.reshape(-1, num_classes), y_loss.reshape(-1), ignore_index=-100)
                        for t, lg in enumerate(all_logits)
                    )
                else:
                    raise ValueError(f"Unsupported loop_loss_mode: {train_cfg.loop_loss_mode}")
            else:
                if train_cfg.layer_cos_weight > 0.0:
                    out = model(x, return_states=True)
                    logits, states = out["logits"], out["states"]
                    ce_loss = F.cross_entropy(logits.reshape(-1, num_classes), y_loss.reshape(-1), ignore_index=-100)
                    S_grid = x.shape[1]
                    cos_pen = sum(
                        1.0 - F.cosine_similarity(
                            states[i][:, :S_grid].float(), states[i + 1][:, :S_grid].float(), dim=-1
                        ).mean()
                        for i in range(len(states) - 1)
                    ) / max(1, len(states) - 1)
                    loss = ce_loss + train_cfg.layer_cos_weight * cos_pen
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, num_classes), y_loss.reshape(-1), ignore_index=-100)

        loss.backward()
        grad_norm_t = (
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), train_cfg.grad_clip)
            if train_cfg.grad_clip > 0
            else None
        )
        optimizer.step()
        steps_since_log += 1

        # Sync GPU -> CPU ONLY on log / eval steps (zero per-step pipeline stall!)
        if step == 1 or step % train_cfg.log_interval == 0 or step == train_cfg.total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            sps = steps_since_log / max(1e-6, now - t_log) if step > 1 else 0.0
            elapsed_m = (now - t_start) / 60.0
            loss_val = float(loss.detach().item())
            gn_val = float(grad_norm_t.item()) if grad_norm_t is not None else 0.0
            print(
                f"step={step:6d}  loss={loss_val:.4f}  gnorm={gn_val:.3f}  lr={lr_now:.2e}  "
                f"sps={sps:5.1f}  elapsed={elapsed_m:4.1f}m",
                flush=True,
            )
            t_log = now
            steps_since_log = 0

        if step % train_cfg.eval_interval == 0 or step == train_cfg.total_steps:
            do_conn = model_cfg.vocab_size <= 4
            val_m = evaluate_split(
                model,
                val_split,
                device,
                use_bf16=use_bf16,
                num_classes=num_classes,
                wall_loss_target=train_cfg.wall_loss_target,
                check_conn=do_conn,
            )
            tr_sub_m = evaluate_split(
                model,
                train_split.slice(512),
                device,
                use_bf16=use_bf16,
                num_classes=num_classes,
                wall_loss_target=train_cfg.wall_loss_target,
                check_conn=do_conn,
            )
            print(
                f"  EVAL step={step} | train_sub={tr_sub_m['exact']:.1f}/{_fmt_conn(tr_sub_m['conn'])}/{tr_sub_m['f1']:.1f} "
                f"| val_id={val_m['exact']:.1f}/{_fmt_conn(val_m['conn'])}/{val_m['f1']:.1f} (loss={val_m['loss']:.5f})",
                flush=True,
            )
            with metrics_path.open("a") as mf:
                mf.write(json.dumps({"step": step, "train_sub": tr_sub_m, "val_id": val_m}) + "\n")

            key = (val_m["exact"], val_m["f1"], -val_m["loss"])
            if key > best_val_key:
                best_val_key = key
                best_step = step
                torch.save(
                    {"step": step, "model": base_model.state_dict(), "model_config": model_cfg.to_dict(), "val_id": val_m},
                    save_dir / "checkpoint_best_val.pt",
                )
                print(
                    f"  [BEST VAL] step={step} exact={val_m['exact']:.2f}% conn={_fmt_conn(val_m['conn'], 2)}% f1={val_m['f1']:.2f}%",
                    flush=True,
                )

        if step % train_cfg.ckpt_interval == 0 or step == train_cfg.total_steps:
            torch.save(
                {"step": step, "model": base_model.state_dict(), "model_config": model_cfg.to_dict()},
                save_dir / "checkpoint.pt",
            )

    # 3. Blind final test evaluation on best_val checkpoint
    summary: dict[str, Any] = {
        "arch": model_cfg.arch,
        "params": n_params,
        "best_val_step": best_step,
        "total_minutes": round((time.perf_counter() - t_start) / 60.0, 2),
        "best_val_test": {},
    }
    if train_cfg.blind_test and test_splits:
        ck = torch.load(save_dir / "checkpoint_best_val.pt", map_location=device, weights_only=False)
        base_model.load_state_dict(ck["model"])
        do_conn = model_cfg.vocab_size <= 4
        for tname, tsp in test_splits.items():
            summary["best_val_test"][tname] = evaluate_split(
                base_model,
                tsp,
                device,
                use_bf16=use_bf16,
                num_classes=num_classes,
                wall_loss_target=train_cfg.wall_loss_target,
                check_conn=do_conn,
            )
        (save_dir / "fair_test_eval.json").write_text(json.dumps(summary, indent=2))
        tid = summary["best_val_test"].get("test_id")
        if tid:
            print(
                f"  [BLIND TEST @ best_val={best_step}] test_id={tid['exact']:.1f}/{_fmt_conn(tid['conn'])}/{tid['f1']:.1f}",
                flush=True,
            )

    print(f"Done in {summary['total_minutes']:.2f} min.", flush=True)
    return summary
