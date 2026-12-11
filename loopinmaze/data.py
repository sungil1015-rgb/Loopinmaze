"""Fast GPU-resident Maze Dataset & Loader for LoopInMaze.

Why GPU-resident?
  A 100,000-maze 15x15 dataset (uint8 tokens + int8 targets) occupies only ~45 MB total
  (< 0.15% of a 32 GB GPU). Pre-loading it straight onto GPU VRAM eliminates:
    - Python per-step list/slice overhead
    - CPU->GPU PCIe copies
    - DataLoader multiprocessing overhead

Compatible with existing `dataset.pt` files from `loopedtransformer/data/` AND any new
dataset saved via `save_maze_dataset()`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class MazeSplit:
    tokens: torch.Tensor        # (N, S) uint8 or int16
    targets: torch.Tensor       # (N, S) int8 (0/1 or 0/1/2, -100 = ignore)
    path_lengths: torch.Tensor  # (N,) int16
    grid_size: int = 15

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def slice(self, n: int) -> "MazeSplit":
        n = min(n, len(self))
        return MazeSplit(
            tokens=self.tokens[:n],
            targets=self.targets[:n],
            path_lengths=self.path_lengths[:n],
            grid_size=self.grid_size,
        )


def load_maze_dataset(path: str | Path) -> tuple[dict[str, MazeSplit], dict[str, Any]]:
    """Load any standard dataset.pt (compatible with loopedtransformer & loopinmaze)."""
    p = Path(path)
    if p.is_dir():
        p = p / "dataset.pt"
    raw = torch.load(p, map_location="cpu", weights_only=False)
    meta = dict(raw.get("meta", {}))
    g = int(meta.get("grid_size", math.isqrt(raw["splits"]["train"]["tokens"].shape[1])))
    splits: dict[str, MazeSplit] = {}
    for name, sd in raw["splits"].items():
        sp_g = int(sd.get("grid_size", math.isqrt(sd["tokens"].shape[1])))
        splits[name] = MazeSplit(
            tokens=sd["tokens"],
            targets=sd["targets"],
            path_lengths=sd["path_lengths"],
            grid_size=sp_g,
        )
    return splits, meta


def save_maze_dataset(out_dir: str | Path, splits: dict[str, MazeSplit], meta: dict[str, Any]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "splits": {
            k: {
                "tokens": sp.tokens.cpu(),
                "targets": sp.targets.cpu(),
                "path_lengths": sp.path_lengths.cpu(),
            }
            for k, sp in splits.items()
        },
    }
    pt_path = out / "dataset.pt"
    torch.save(payload, pt_path)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return pt_path


def augment_d4_gpu(tokens: torch.Tensor, targets: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized on-GPU D4 (8-symmetry rotation + flip) augmentation with zero CPU overhead."""
    B = tokens.shape[0]
    dev = tokens.device
    t2 = tokens.view(B, g, g)
    y2 = targets.view(B, g, g)

    # Random vertical flip, horizontal flip, and transpose independently -> exact uniform D4 (2*2*2=8)
    fv = torch.randint(0, 2, (B, 1, 1), device=dev, dtype=torch.bool)
    fh = torch.randint(0, 2, (B, 1, 1), device=dev, dtype=torch.bool)
    tr = torch.randint(0, 2, (B, 1, 1), device=dev, dtype=torch.bool)

    t2 = torch.where(fv, torch.flip(t2, dims=[1]), t2)
    y2 = torch.where(fv, torch.flip(y2, dims=[1]), y2)
    t2 = torch.where(fh, torch.flip(t2, dims=[2]), t2)
    y2 = torch.where(fh, torch.flip(y2, dims=[2]), y2)
    t2 = torch.where(tr, t2.transpose(1, 2), t2)
    y2 = torch.where(tr, y2.transpose(1, 2), y2)
    return t2.reshape(B, g * g), y2.reshape(B, g * g)


class GPUMazeBatcher:
    """Zero-overhead batch sampler that keeps the entire train split in GPU VRAM (~45 MB / 100k)."""

    def __init__(
        self,
        split: MazeSplit,
        device: torch.device,
        gpu_resident: bool = True,
        d4_aug: bool = False,
        seed: int = 42,
    ):
        self.n = len(split)
        self.grid_size = split.grid_size
        self.device = device
        self.gpu_resident = gpu_resident and (device.type == "cuda")
        self.d4_aug = d4_aug
        self.gen = torch.Generator(device=device if self.gpu_resident else "cpu").manual_seed(seed)

        if self.gpu_resident:
            self.tokens = split.tokens.to(device, non_blocking=True)
            self.targets = split.targets.to(device, non_blocking=True)
        else:
            self.tokens = split.tokens.pin_memory() if device.type == "cuda" else split.tokens
            self.targets = split.targets.pin_memory() if device.type == "cuda" else split.targets

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gpu_resident:
            idx = torch.randint(0, self.n, (batch_size,), generator=self.gen, device=self.device)
            x = self.tokens[idx].long()
            y = self.targets[idx].long()
        else:
            idx = torch.randint(0, self.n, (batch_size,), generator=self.gen)
            x = self.tokens[idx].to(self.device, dtype=torch.long, non_blocking=True)
            y = self.targets[idx].to(self.device, dtype=torch.long, non_blocking=True)
        if self.d4_aug:
            x, y = augment_d4_gpu(x, y, self.grid_size)
        return x, y
