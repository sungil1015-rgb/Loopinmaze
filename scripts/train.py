#!/usr/bin/env python3
"""Clean single-entrypoint training CLI for LoopInMaze Core-4 x 5-Band experiments."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loopinmaze.config import DIFFICULTY_BANDS, ModelConfig, TrainConfig
from loopinmaze.trainer import train


def parse_args() -> tuple[ModelConfig, TrainConfig]:
    p = argparse.ArgumentParser(description="Train a Core-4 model (ouro-2x8, ouro-4x4, basis4-16, deep-16) on 2D Mazes.")
    # Architecture (Candidate A defaults: dim=128, n_heads=4, d_head=32, D_eff=16)
    p.add_argument("--arch", type=str, default="ouro-2x8", help="ouro-1x16 | ouro-2x8 | ouro-4x4 | deep-16")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--ffn_multiple_of", type=int, default=64)
    p.add_argument("--no_2d_rope", action="store_true")
    p.add_argument("--attn_mask_mode", choices=["global", "static_wall", "no_wall", "nb4", "win3", "win5", "win7"], default="global")
    p.add_argument("--emb_init_mode", choices=["default", "ortho_unit"], default="default")
    p.add_argument("--n_registers", type=int, default=0)
    p.add_argument("--register_pos_mode", choices=["none", "grid"], default="none")
    p.add_argument("--no_zero_init", action="store_true")
    p.add_argument("--drop_path_rate", type=float, default=0.0)
    p.add_argument("--layer_shuffle", action="store_true", help="Randomly permute layer execution order each training step (deep-N)")
    p.add_argument("--layer_shuffle_mode", choices=["chunk", "within_stage", "comp_loop2"], default="chunk")
    p.add_argument("--layer_shuffle_group", type=int, default=1)
    p.add_argument("--bus_dim", type=int, default=0, help="Optional shared narrow residual bus width (0 = disabled)")

    # Data & output (specify --band OR explicit --dataset_path)
    p.add_argument("--band", choices=list(DIFFICULTY_BANDS.keys()), default=None, help="Shortcut for 5 standard 15x15 bands")
    p.add_argument("--dataset_path", type=str, default=None, help="Explicit path to dataset.pt (overrides --band)")
    p.add_argument("--save_dir", type=str, default=None, help="Output dir (defaults to outputs/<band>/<arch>_s<seed>)")
    p.add_argument("--train_size", type=int, default=50000)
    p.add_argument("--val_size", type=int, default=2048)
    p.add_argument("--no_gpu_resident", action="store_true")
    p.add_argument("--train_d4_aug", action="store_true", help="Enable vectorized on-GPU D4 symmetry augmentation")

    # Optimization
    p.add_argument("--total_steps", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--apply_alpha_wd", action="store_true", help="Apply weight decay to 1D norms & basis alpha too")
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--loop_loss_mode", choices=["final", "random_depth", "multistep"], default="final")
    p.add_argument("--loop_min_k", type=int, default=4)
    p.add_argument("--wall_loss_target", type=int, default=0, help="0 = supervise walls as class 0 (default); -100 = ignore walls")
    p.add_argument("--layer_cos_weight", type=float, default=0.0, help="Adjacent-layer cosine penalty weight (0 = disabled)")

    # Logging & reproducibility
    p.add_argument("--log_interval", type=int, default=2000)
    p.add_argument("--eval_interval", type=int, default=2000)
    p.add_argument("--ckpt_interval", type=int, default=10000)
    p.add_argument("--no_blind_test", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")

    args = p.parse_args()
    if args.dataset_path is None:
        if args.band is None:
            p.error("Provide either --band {easy,mid,hard,extreme,full} or --dataset_path")
        ds_path = str(ROOT / DIFFICULTY_BANDS[args.band][2])
    else:
        ds_path = args.dataset_path

    if args.save_dir is None:
        band_tag = args.band if args.band is not None else "custom"
        save_dir = str(ROOT / "outputs" / band_tag / f"{args.arch}_d{args.dim}_h{args.n_heads}_s{args.seed}")
    else:
        save_dir = args.save_dir

    mcfg = ModelConfig(
        arch=args.arch,
        dim=args.dim,
        n_heads=args.n_heads,
        ffn_multiple_of=args.ffn_multiple_of,
        use_2d_rope=not args.no_2d_rope,
        attn_mask_mode=args.attn_mask_mode,
        emb_init_mode=args.emb_init_mode,
        n_registers=args.n_registers,
        register_pos_mode=args.register_pos_mode,
        zero_init=not args.no_zero_init,
        drop_path_rate=args.drop_path_rate,
        layer_shuffle=args.layer_shuffle,
        layer_shuffle_mode=args.layer_shuffle_mode,
        layer_shuffle_group=args.layer_shuffle_group,
        bus_dim=args.bus_dim,
    )
    tcfg = TrainConfig(
        dataset_path=ds_path,
        save_dir=save_dir,
        train_size=args.train_size,
        val_size=args.val_size,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        wd=args.wd,
        no_alpha_wd=not args.apply_alpha_wd,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        precision=args.precision,
        compile_model=not args.no_compile,
        gpu_resident_data=not args.no_gpu_resident,
        train_d4_aug=args.train_d4_aug,
        loop_loss_mode=args.loop_loss_mode,
        loop_min_k=args.loop_min_k,
        wall_loss_target=args.wall_loss_target,
        layer_cos_weight=args.layer_cos_weight,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        ckpt_interval=args.ckpt_interval,
        blind_test=not args.no_blind_test,
        seed=args.seed,
        device=args.device,
    )
    return mcfg, tcfg


if __name__ == "__main__":
    mcfg, tcfg = parse_args()
    train(mcfg, tcfg)
