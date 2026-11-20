"""Minimal distributed helpers (torchrun / single process), shared by the VAE and LDM trainers.

Design (see stream.py docstring): each rank owns its own producer and takes global chunks
``c ≡ rank (mod world)``; gradients are all-reduced by DDP; checkpoints, W&B and in-flight evals
run on rank 0 only. ``world == 1`` is the single-GPU path and must behave exactly like the
pre-DDP code, so every helper degrades to a no-op there.
"""
from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def init_distributed(backend: str = "nccl", timeout_minutes: int = 60) -> tuple[int, int, int]:
    """Init the process group from torchrun env vars. Returns ``(rank, world, local_rank)``.

    Single process (no ``WORLD_SIZE`` / ``WORLD_SIZE == 1``) returns ``(0, 1, 0)`` and does not
    create a process group.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return 0, 1, 0
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_minutes))
    return rank, world, local


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main() -> bool:
    return rank() == 0


def barrier() -> None:
    if is_distributed():
        dist.barrier()


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    """Mean of ``t`` over ranks (in place copy returned); identity when not distributed."""
    if not is_distributed():
        return t
    t = t.clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t / world_size()


def broadcast_object(obj, src: int = 0):
    if not is_distributed():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def cleanup() -> None:
    if is_distributed():
        dist.destroy_process_group()
