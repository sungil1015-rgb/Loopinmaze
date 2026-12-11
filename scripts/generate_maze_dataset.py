#!/usr/bin/env python3
"""Standalone Zero-Dependency Maze Dataset Generator for LoopInMaze.

Generates 100% schema-compatible `.pt` datasets for BOTH:
  - 2D Parallel Maze training (`scripts/train.py`, `loopinmaze/data.py`)
  - 1D Autoregressive Maze training (`scripts/train_qa_maze_lm.py`, `loopinmaze/qa_maze_lm.py`)

Algorithm (exact match to the paper's canonical master bank):
  1. Iterative DFS spanning-tree perfect maze on odd `grid_size x grid_size`.
  2. Braid cycles: independently open interior walls separating two free cells with `braid_prob=0.15`
     (`braid_prob=0.0` for pure-tree topology controls).
  3. BFS from sampled start cells; accept ONLY pairs `(S, G)` with a **strictly unique shortest path**
     (`count[G] == 1`) of length in `[d_lo, d_hi]` (uniformly sampled across path lengths when `uniform_d=True`).
  4. Global **D4-symmetry canonical deduplication** (all 8 rotations & reflections) guaranteeing
     0 overlap across train/val/test splits of the same grid size.

Token encoding (`tokens`: uint8, flattened `g*g`):
  - `0`: Wall
  - `1`: Corridor (free cell)
  - `2`: Start (`S`)
  - `3`: Goal (`G`)

Target encoding (`targets`: int8, flattened `g*g`):
  - `-100`: Wall (ignored in default masked loss; overridden to `0` at runtime when `--wall_loss_target 0`)
  - `0`: Non-path corridor
  - `1`: Unique shortest path (including `S` and `G`)

Usage examples:
  # Quick smoke-test dataset (~2 seconds) -> data/maze15_quick.pt
  python scripts/generate_maze_dataset.py --preset quick

  # Full canonical 100k master bank -> data/maze15_master_100k.pt
  python scripts/generate_maze_dataset.py --preset 100k

  # Full canonical 1M master bank -> data/maze15_master_1m.pt
  python scripts/generate_maze_dataset.py --preset 1m
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

WALL = 0
FREE = 1
START = 2
GOAL = 3


def generate_maze_grid(rng: random.Random, grid_size: int, braid_prob: float) -> list[list[int]]:
    """Generate a spanning-tree maze via iterative DFS and optionally add braid cycles."""
    g = grid_size
    grid = [[WALL for _ in range(g)] for _ in range(g)]

    rooms_r = list(range(1, g, 2))
    rooms_c = list(range(1, g, 2))
    sr, sc = rng.choice(rooms_r), rng.choice(rooms_c)

    grid[sr][sc] = FREE
    stack = [(sr, sc)]
    dirs = [(-2, 0), (2, 0), (0, -2), (0, 2)]

    while stack:
        r, c = stack[-1]
        neighbors = []
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 1 <= nr < g - 1 and 1 <= nc < g - 1 and grid[nr][nc] == WALL:
                neighbors.append((nr, nc, r + dr // 2, c + dc // 2))
        if neighbors:
            nr, nc, wr, wc = rng.choice(neighbors)
            grid[wr][wc] = FREE
            grid[nr][nc] = FREE
            stack.append((nr, nc))
        else:
            stack.pop()

    if braid_prob > 0.0:
        candidates = []
        for r in range(1, g - 1):
            for c in range(1, g - 1):
                if grid[r][c] != WALL:
                    continue
                horiz = grid[r][c - 1] == FREE and grid[r][c + 1] == FREE
                vert = grid[r - 1][c] == FREE and grid[r + 1][c] == FREE
                if horiz ^ vert:
                    candidates.append((r, c))
        for r, c in candidates:
            if rng.random() < braid_prob:
                grid[r][c] = FREE

    return grid


def bfs_shortest_paths(
    grid: list[list[int]], start: tuple[int, int]
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int] | None], dict[tuple[int, int], int]]:
    """Run BFS returning shortest distances, parent pointers, and shortest-path counts (capped at 2)."""
    g = len(grid)
    dist: dict[tuple[int, int], int] = {start: 0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    count: dict[tuple[int, int], int] = {start: 1}
    q = deque([start])

    while q:
        r, c = q.popleft()
        d_next = dist[(r, c)] + 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < g and 0 <= nc < g and grid[nr][nc] != WALL:
                nxt = (nr, nc)
                if nxt not in dist:
                    dist[nxt] = d_next
                    parent[nxt] = (r, c)
                    count[nxt] = count[(r, c)]
                    q.append(nxt)
                elif dist[nxt] == d_next:
                    count[nxt] = min(2, count[nxt] + count[(r, c)])
    return dist, parent, count


def d4_canonical_hash(tok_1d: np.ndarray, g: int) -> bytes:
    """8-way D4-symmetry canonical hash (rotations + reflections) of a full maze."""
    t2d = tok_1d.reshape(g, g)
    best = None
    cur = t2d
    for _ in range(4):
        for cand in (cur, np.fliplr(cur)):
            b = cand.tobytes()
            if best is None or b < best:
                best = b
        cur = np.rot90(cur)
    assert best is not None
    return hashlib.blake2b(best, digest_size=12).digest()


def sample_unique_sp(
    rng: random.Random,
    g: int,
    braid_prob: float,
    d_lo: int,
    d_hi: int,
    uniform_d: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample one maze with a strictly unique shortest path of length in [d_lo, d_hi]."""
    target_d = rng.randint(d_lo, d_hi) if (uniform_d and d_lo < d_hi) else None
    n_starts = 12 if (target_d is not None and target_d >= 50) else 6

    while True:
        grid = generate_maze_grid(rng, g, braid_prob)
        free = [(r, c) for r in range(1, g - 1) for c in range(1, g - 1) if grid[r][c] == FREE]
        rng.shuffle(free)

        for s in free[:n_starts]:
            dist, parent, count = bfs_shortest_paths(grid, s)
            if target_d is not None:
                cands = [u for u, d in dist.items() if d == target_d and count[u] == 1]
            else:
                cands = [u for u, d in dist.items() if d_lo <= d <= d_hi and count[u] == 1]
            if not cands:
                continue

            goal = rng.choice(cands)
            d_pick = dist[goal]
            path_cells = set()
            cur: tuple[int, int] | None = goal
            while cur is not None:
                path_cells.add(cur)
                cur = parent[cur]

            toks = np.array(grid, dtype=np.uint8)
            tgts = np.where(toks == WALL, -100, 0).astype(np.int8)
            for pr, pc in path_cells:
                tgts[pr, pc] = 1
            toks[s[0], s[1]] = START
            toks[goal[0], goal[1]] = GOAL
            return toks.reshape(-1), tgts.reshape(-1), int(d_pick)


def _worker_gen(
    args: tuple[str, int, float, int, int, int, bool, int],
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, list[bytes]]:
    split_name, g, braid, count, d_lo, d_hi, uniform_d, seed = args
    rng = random.Random(seed)
    toks = np.empty((count, g * g), dtype=np.uint8)
    tgts = np.empty((count, g * g), dtype=np.int8)
    dists = np.empty(count, dtype=np.int16)
    hashes: list[bytes] = []
    seen: set[bytes] = set()
    i = 0
    while i < count:
        tk, tg, dp = sample_unique_sp(rng, g, braid, d_lo, d_hi, uniform_d)
        h = d4_canonical_hash(tk, g)
        if h in seen:
            continue
        seen.add(h)
        toks[i] = tk
        tgts[i] = tg
        dists[i] = dp
        hashes.append(h)
        i += 1
    return split_name, toks, tgts, dists, hashes


def build_specs(preset: str, train_size: int | None, eval_size: int | None, include_large_zs: bool) -> list[tuple[Any, ...]]:
    if preset == "quick":
        tr_n = train_size or 2000
        ev_n = eval_size or 256
        specs = [
            ("train",          15, 0.15, tr_n,  4, 42, True,  100000, 4),
            ("val_id",         15, 0.15, ev_n,  4, 42, True,  200000, 2),
            ("test_id",        15, 0.15, ev_n,  4, 42, True,  210000, 2),
            ("test_ood_d50",   15, 0.15, ev_n, 50, 50, False, 270000, 2),
            ("test_ood_d58",   15, 0.15, ev_n, 58, 58, False, 290000, 4),
            ("zeroshot_19x19", 19, 0.15, ev_n, 20, 50, True,  410000, 2),
        ]
        return specs

    tr_n = train_size or (1000000 if preset == "1m" else 100000)
    ev_n = eval_size or 4096
    tr_chunks = 64 if tr_n >= 500000 else 32
    specs = [
        ("train",             15, 0.15, tr_n,  4, 42, True,  100000, tr_chunks),
        ("val_id",            15, 0.15, ev_n,  4, 42, True,  200000,  4),
        ("test_id",           15, 0.15, ev_n,  4, 42, True,  210000,  4),
        ("test_easy",         15, 0.15, ev_n,  4, 12, True,  220000,  4),
        ("test_mid",          15, 0.15, ev_n, 13, 22, True,  230000,  4),
        ("test_hard",         15, 0.15, ev_n, 23, 32, True,  240000,  4),
        ("test_extreme",      15, 0.15, ev_n, 33, 42, True,  250000,  4),
        ("test_ood_d46",      15, 0.15, ev_n, 46, 46, False, 260000,  8),
        ("test_ood_d50",      15, 0.15, ev_n, 50, 50, False, 270000,  8),
        ("test_ood_d54",      15, 0.15, ev_n, 54, 54, False, 280000, 16),
        ("test_ood_d58",      15, 0.15, ev_n, 58, 58, False, 290000, 32),
        ("test_tree_id",      15, 0.00, ev_n,  4, 42, True,  300000,  4),
        ("test_tree_ood_d50", 15, 0.00, ev_n, 50, 50, False, 310000,  8),
        ("zeroshot_19x19",    19, 0.15, ev_n, 20, 50, True,  410000,  8),
    ]
    if include_large_zs:
        specs.extend([
            ("zeroshot_21x21", 21, 0.15, ev_n, 24, 56, True, 420000,  8),
            ("zeroshot_25x25", 25, 0.15, ev_n, 30, 64, True, 430000, 16),
            ("zeroshot_31x31", 31, 0.15, ev_n, 40, 80, True, 440000, 32),
        ])
    return specs


def main() -> None:
    p = argparse.ArgumentParser(description="Generate LoopInMaze canonical maze dataset (.pt)")
    p.add_argument("--preset", choices=["quick", "100k", "1m"], default="quick")
    p.add_argument("--train_size", type=int, default=None, help="Override train split size")
    p.add_argument("--eval_size", type=int, default=None, help="Override eval split size")
    p.add_argument("--include_large_zs", action="store_true", help="Also build 21x21, 25x25, 31x31 zero-shot splits")
    p.add_argument("--output", type=str, default=None, help="Output .pt file path")
    p.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 2)))
    p.add_argument("--seed_offset", type=int, default=0)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    default_out = {
        "quick": root / "data/maze15_quick.pt",
        "100k": root / "data/maze15_master_100k.pt",
        "1m": root / "data/maze15_master_1m.pt",
    }[args.preset]
    out_path = Path(args.output) if args.output else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    specs = build_specs(args.preset, args.train_size, args.eval_size, args.include_large_zs)
    t0 = time.time()
    print(f"Generating preset='{args.preset}' ({len(specs)} splits) with {args.workers} workers -> {out_path}", flush=True)

    jobs = []
    for name, g, braid, count, d_lo, d_hi, uniform_d, base_seed, n_chunks in specs:
        n_chunks = min(n_chunks, max(1, count))
        base = count // n_chunks
        rem = count % n_chunks
        for ci in range(n_chunks):
            c = base + (1 if ci < rem else 0)
            if c > 0:
                jobs.append((name, g, braid, c, d_lo, d_hi, uniform_d, base_seed + args.seed_offset + ci * 997))

    grouped: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, list[bytes]]]] = {s[0]: [] for s in specs}
    if args.workers <= 1:
        for job in jobs:
            name, tk, tg, dp, hs = _worker_gen(job)
            grouped[name].append((tk, tg, dp, hs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for name, tk, tg, dp, hs in ex.map(_worker_gen, jobs):
                grouped[name].append((tk, tg, dp, hs))

    # Global D4-symmetry deduplication across all splits of the same grid size
    global_seen: dict[int, set[bytes]] = {}
    splits_out: dict[str, dict[str, Any]] = {}
    meta_splits: dict[str, dict[str, Any]] = {}
    total_replaced = 0

    for name, g, braid, count, d_lo, d_hi, uniform_d, base_seed, _ in specs:
        toks = np.concatenate([x[0] for x in grouped[name]], axis=0)
        tgts = np.concatenate([x[1] for x in grouped[name]], axis=0)
        dists = np.concatenate([x[2] for x in grouped[name]], axis=0)
        hashes = [h for x in grouped[name] for h in x[3]]

        seen_g = global_seen.setdefault(g, set())
        rng = random.Random(base_seed + args.seed_offset + 777777)
        replaced = 0
        for i, h in enumerate(hashes):
            if h not in seen_g:
                seen_g.add(h)
                continue
            while True:
                tk, tg, dp = sample_unique_sp(rng, g, braid, d_lo, d_hi, uniform_d)
                nh = d4_canonical_hash(tk, g)
                if nh not in seen_g:
                    seen_g.add(nh)
                    toks[i] = tk
                    tgts[i] = tg
                    dists[i] = dp
                    replaced += 1
                    break
        total_replaced += replaced
        splits_out[name] = {
            "tokens": torch.from_numpy(toks),
            "targets": torch.from_numpy(tgts),
            "path_lengths": torch.from_numpy(dists),
            "grid_size": int(g),
        }
        meta_splits[name] = {
            "n": int(len(toks)),
            "grid_size": int(g),
            "braid_prob": float(braid),
            "d_min": int(dists.min()),
            "d_max": int(dists.max()),
            "d_mean": round(float(dists.mean()), 2),
            "cross_chunk_replaced": int(replaced),
        }
        print(
            f"  {name:18s} | n={len(toks):>7,d} | g={g}x{g} | d=[{dists.min():2d}, {dists.max():2d}] "
            f"(mean={dists.mean():5.2f}) | dedup_replaced={replaced}",
            flush=True,
        )

    meta = {
        "name": out_path.stem,
        "preset": args.preset,
        "grid_size": 15,
        "vocab_size": 4,
        "num_classes": 2,
        "unique_shortest_path": True,
        "dedup_d4_symmetry": True,
        "global_d4_collisions": 0,
        "total_cross_chunk_replaced": int(total_replaced),
        "build_sec": round(time.time() - t0, 2),
        "splits": meta_splits,
    }
    torch.save({"meta": meta, "splits": splits_out}, out_path)
    meta_path = out_path.with_name(f"{out_path.stem}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {meta['build_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
