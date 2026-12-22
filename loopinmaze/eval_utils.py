"""Fast evaluation metrics (Exact / Conn / F1) & K-sweep utilities for LoopInMaze.

Optimization:
  When a prediction is Exact-matched to ground truth, S->G connectivity is mathematically
  guaranteed to be True -> BFS connectivity check runs ONLY on non-exact samples, speeding
  up mid-training validation by 10x-50x once accuracy rises.
"""
from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import MazeSplit
from .model import LoopedMazeTransformer


def is_s_to_g_connected(tokens_1d: list[int], preds_1d: list[int], g: int, num_classes: int = 2) -> bool:
    """Check 4-neighbor S->G connectivity on predicted path cells (class 1 for 2-class, class 2 for 3-class)."""
    path_cls = 2 if num_classes == 3 else 1
    try:
        s_idx = tokens_1d.index(2)
        g_idx = tokens_1d.index(3)
    except ValueError:
        return False

    if preds_1d[s_idx] != path_cls or preds_1d[g_idx] != path_cls:
        return False

    sr, sc = divmod(s_idx, g)
    gr, gc = divmod(g_idx, g)
    visited = {(sr, sc)}
    q = deque([(sr, sc)])
    while q:
        r, c = q.popleft()
        if (r, c) == (gr, gc):
            return True
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < g and 0 <= nc < g and (nr, nc) not in visited:
                ni = nr * g + nc
                if num_classes == 2 and tokens_1d[ni] == 0:
                    continue
                if preds_1d[ni] == path_cls:
                    visited.add((nr, nc))
                    q.append((nr, nc))
    return False


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    split: MazeSplit,
    device: torch.device,
    batch_size: int = 256,
    use_bf16: bool = True,
    K: int | None = None,
    num_classes: int = 2,
    wall_loss_target: int = -100,
    check_conn: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a MazeSplit and return Exact / Conn / F1 + CE loss."""
    was_training = model.training
    model.eval()
    N = len(split)
    g = split.grid_size
    path_cls = 2 if num_classes == 3 else 1
    do_conn = bool(int(split.tokens.max().item()) <= 3) if check_conn is None else bool(check_conn)
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()

    exact_cnt = 0
    conn_cnt = 0
    tp = fp = fn = 0
    loss_sum = 0.0
    valid_tok_sum = 0

    is_looped = isinstance(model, LoopedMazeTransformer) or hasattr(model, "_orig_mod") and isinstance(model._orig_mod, LoopedMazeTransformer)

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        xb = split.tokens[st:en].to(device, dtype=torch.long)
        yb = split.targets[st:en].to(device, dtype=torch.long)
        if wall_loss_target >= 0:
            yb = torch.where(xb == 0, torch.full_like(yb, wall_loss_target), yb)
        with ctx:
            logits = model(xb, K=K) if (is_looped and K is not None) else model(xb)
            lg = logits[..., :num_classes]
            loss_b = F.cross_entropy(lg.reshape(-1, num_classes), yb.reshape(-1), ignore_index=-100, reduction="sum")
        valid = yb != -100
        loss_sum += float(loss_b.item())
        valid_tok_sum += int(valid.sum().item())

        preds = lg.argmax(dim=-1)
        exact_mask = ((preds == yb) | (~valid)).all(dim=-1)  # (B,)
        exact_cnt += int(exact_mask.sum().item())

        t_pos = (yb == path_cls) & valid
        p_pos = (preds == path_cls) & valid
        tp += int((t_pos & p_pos).sum().item())
        fp += int((~t_pos & p_pos).sum().item())
        fn += int((t_pos & ~p_pos).sum().item())

        if do_conn:
            # Fast path: Exact samples are automatically connected; only BFS non-exact samples!
            conn_cnt += int(exact_mask.sum().item())
            non_exact_idxs = (~exact_mask).nonzero(as_tuple=False).flatten().tolist()
            if non_exact_idxs:
                tok_cpu = split.tokens[st:en]
                pred_cpu = preds.cpu()
                for j in non_exact_idxs:
                    if is_s_to_g_connected(tok_cpu[j].tolist(), pred_cpu[j].tolist(), g, num_classes=num_classes):
                        conn_cnt += 1

    if was_training:
        model.train()

    f1 = (2.0 * tp / max(1, 2 * tp + fp + fn)) * 100.0
    return {
        "n": N,
        "exact": round(exact_cnt / N * 100.0, 2),
        "conn": round(conn_cnt / N * 100.0, 2) if do_conn else None,
        "f1": round(f1, 2),
        "loss": round(loss_sum / max(1, valid_tok_sum), 5),
    }
