"""Elastic resume helpers shared by the VAE and LDM trainers (short chained links on whatever GPUs the queue gives).

Two ideas:

* **Global batch is the invariant, the world size is not.** ``global_batch`` items per optimizer step
  (``micro_batch`` items per forward/backward, the unit that defines the per-rank free-bits / loss statistics) is fixed
  by the config. A run on ``w`` ranks takes ``global_batch / w`` items per rank per step and accumulates
  ``per_rank / micro_batch`` micro-batches (``no_sync`` on all but the last). With ``micro_batch`` equal to the batch
  one rank sees in the reference 8-GPU run, 1, 2, 4 or 8 ranks compute the same step up to floating point order.
* **The data cursor is a global chunk frontier.** Rank ``r`` of ``w`` takes global chunks ``offset + e*k*w + r*k ...``
  (``k`` = chunks per rank-epoch). Resume checkpoints are written only at *round boundaries* (every rank has just
  finished its epoch), so the checkpoint's position is exactly ``frontier = offset + epoch * w * k`` chunks, and a
  resume on a different world size starts a new segment at that frontier (``offset = frontier``, ``epoch = 0``):
  no chunk is repeated or skipped. Same world size + same per-rank batch resumes exactly as before (mid-epoch ok).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatchPlan:
    global_batch: int      # items per optimizer step, all ranks
    per_rank: int          # items per rank per step (= global_batch // world)
    micro: int             # items per forward/backward
    n_micro: int           # micro-batches per step (gradient accumulation)
    elastic: bool          # True when global_batch was set (world may change between links)


def resolve_batches(*, batch_size: int, world: int, global_batch: int | None = None,
                    micro_batch: int | None = None) -> BatchPlan:
    """Legacy (``global_batch is None``): ``batch_size`` is per rank, no accumulation. Elastic: ``global_batch`` is
    split over ``world`` ranks and accumulated in ``micro_batch`` pieces (default: one piece = the whole per-rank batch)."""
    world = max(1, int(world))
    if global_batch is None:
        mb = int(micro_batch) if micro_batch else int(batch_size)
        if batch_size % mb:
            raise ValueError(f"batch_size {batch_size} not divisible by micro_batch {mb}")
        return BatchPlan(batch_size * world, int(batch_size), mb, int(batch_size) // mb, False)
    g = int(global_batch)
    if g % world:
        raise ValueError(f"global_batch {g} not divisible by world {world}")
    per_rank = g // world
    mb = int(micro_batch) if micro_batch else per_rank
    if mb > per_rank:
        mb = per_rank   # fewer items per rank than the reference micro-batch (e.g. 8 ranks of 1024 with micro 2048)
    if per_rank % mb:
        raise ValueError(f"per-rank batch {per_rank} (= global {g} / world {world}) not divisible by micro_batch {mb}")
    return BatchPlan(g, per_rank, mb, per_rank // mb, True)


def normalized_cursor(epoch: int, batch_in_epoch: int, steps_per_epoch: int) -> tuple[int, int]:
    """``(epoch, steps_per_epoch)`` (a round just completed, not yet rolled over) -> ``(epoch + 1, 0)``."""
    if batch_in_epoch >= steps_per_epoch:
        return int(epoch) + 1, 0
    return int(epoch), int(batch_in_epoch)


def resume_cursor(saved_geom: dict | None, *, saved_epoch: int, saved_batch_in_epoch: int, cur_world: int,
                  cur_per_rank: int, cur_steps_per_epoch: int, chunks_per_epoch_per_rank: int = 1) -> dict:
    """Where to continue the data stream.

    Returns ``{"chunk_offset", "epoch", "batch_in_epoch", "exact"}``. ``exact`` is True when the saved world size, per-rank
    batch and cursor semantics equal the current ones (mid-epoch cursors allowed); otherwise the checkpoint must sit on a
    round boundary and the new segment starts at the global chunk frontier.
    """
    g = saved_geom or {}
    sw = int(g.get("world", 1))
    sp = int(g.get("per_rank_batch", cur_per_rank))
    off = int(g.get("chunk_offset", 0))
    k = int(g.get("chunks_per_epoch_per_rank", chunks_per_epoch_per_rank))
    spe = int(g.get("steps_per_epoch", cur_steps_per_epoch if sp == cur_per_rank else 0)) or None
    if sw == int(cur_world) and sp == int(cur_per_rank) and k == int(chunks_per_epoch_per_rank):
        return {"chunk_offset": off, "epoch": int(saved_epoch), "batch_in_epoch": int(saved_batch_in_epoch), "exact": True}
    if spe is None:
        raise ValueError("elastic resume needs steps_per_epoch in the checkpoint geometry (checkpoint predates elastic resume)")
    if saved_batch_in_epoch not in (0, spe):
        raise ValueError(
            f"cannot resume on world {cur_world} (per-rank batch {cur_per_rank}) from a checkpoint taken mid-round "
            f"(world {sw}, per-rank batch {sp}, batch {saved_batch_in_epoch}/{spe}): elastic resume needs a round-boundary "
            "checkpoint (all checkpoints written by this version are; older ones must resume on the same world size)")
    ep, bi = normalized_cursor(saved_epoch, saved_batch_in_epoch, spe)
    frontier = off + ep * sw * k
    return {"chunk_offset": frontier, "epoch": 0, "batch_in_epoch": 0, "exact": False}
