"""Fitting constant directions: DiffMean (AxBench / Marks & Tegmark), residual-norm calibration, amortized DiT writes.

Positions are every token at index >= ``min_pos`` (BOS excluded by ``min_pos >= 1``); one row at a time, so texts
of any length mix without padding.
"""
from __future__ import annotations

import torch
from torch import Tensor

from specdec_af.analysis.substitution import _inner
from specdec_af.steering.hooks import SteerHooks, StepCtx
from specdec_af.steering.sources import Constant


@torch.no_grad()
def _record(model, hooks: SteerHooks, row, min_pos: int) -> dict | None:
    """``row``: token ids ``[t]``, or ``(ids, start)`` to average only positions >= start (e.g. the response)."""
    dev = next(model.parameters()).device
    row, start = row if isinstance(row, tuple) else (row, 0)
    row = row.to(dev)[None]
    cols = torch.arange(max(min_pos, start), row.shape[1], device=dev)
    if cols.numel() == 0:
        return None
    hooks.arm(cols, record=True)
    _inner(model)(input_ids=row, use_cache=False)
    return hooks.disarm()


@torch.no_grad()
def class_means(model, hooks: SteerHooks, rows: list, *, min_pos: int = 1) -> dict:
    """Token-mean of the residual after each block ``resid [L, d]``, of the MLP write ``m [L, d]`` and of the attention
    write ``a [L, d]``; mean residual norm ``rnorm [L]``; token count ``n``."""
    L, d = hooks.L, hooks.d
    acc = {k: torch.zeros(L, d, dtype=torch.float64) for k in ("resid", "m", "a")}
    nrm = torch.zeros(L, dtype=torch.float64)
    n = 0
    for row in rows:
        st = _record(model, hooks, row, min_pos)
        if st is None:
            continue
        for l in range(L):
            r = st["rout"][l][0].double().cpu()
            acc["resid"][l] += r.sum(0)
            nrm[l] += r.norm(dim=-1).sum()
            acc["m"][l] += st["out"][(l, "mlp_proj_out")][0].double().cpu().sum(0)
            acc["a"][l] += st["out"][(l, "attn_proj_out")][0].double().cpu().sum(0)
        n += int(st["rout"][0].shape[1])
    if n == 0:
        raise ValueError("no positions >= min_pos in any row")
    return {**{k: (v / n).float() for k, v in acc.items()}, "rnorm": (nrm / n).float(), "n": n}


def fit_diffmean(model, hooks: SteerHooks, pos_rows: list, neg_rows: list, *, min_pos: int = 1,
                 neg_means: dict | None = None) -> dict:
    """DiffMean per block: ``resid`` / ``m`` / ``a`` = mean(pos) - mean(neg); ``rnorm`` = the negatives' mean residual
    norm (the scale unit: alpha = 1 adds a vector as long as a typical residual, GLP's r = 1)."""
    p = class_means(model, hooks, pos_rows, min_pos=min_pos)
    q = neg_means if neg_means is not None else class_means(model, hooks, neg_rows, min_pos=min_pos)
    return {"resid": p["resid"] - q["resid"], "m": p["m"] - q["m"], "a": p["a"] - q["a"], "rnorm": q["rnorm"],
            "n_pos": p["n"], "n_neg": q["n"]}


def _unit(v: Tensor) -> Tensor:
    return v / v.norm().clamp_min(1e-12)


def diffmean_source(fit: dict, blocks, *, normalize: bool = True) -> Constant:
    """One block: the residual DiffMean at its output (AxBench / GLP). Several blocks: the per-block MLP-write
    DiffMean (residual DiffMeans would compound). ``normalize``: unit direction x the block's mean residual norm
    (``alpha`` is then GLP's relative coefficient r); else the raw difference."""
    blocks = sorted(blocks)
    vecs = {}
    for l in blocks:
        v = fit["resid"][l] if len(blocks) == 1 else fit["m"][l]
        vecs[l] = (None, _unit(v) * fit["rnorm"][l] if normalize else v)
    return Constant(vecs)


@torch.no_grad()
def amortize(model, hooks: SteerHooks, source, rows: list[Tensor], *, min_pos: int = 32, max_pos: int = 255,
             normalize: bool = False, rnorm: Tensor | None = None) -> Constant:
    """S3: the position-average of a contextual source's alpha = 1 writes over teacher-forced ``rows`` -> a constant
    direction (``normalize``: rescale each block's total write to ``rnorm[l]``)."""
    dev = next(model.parameters()).device
    acc: dict[int, list] = {}
    n = 0
    for i, row in enumerate(rows):
        row = row.to(dev)[None]
        cols = torch.arange(min_pos, min(row.shape[1], max_pos + 1), device=dev)
        if cols.numel() == 0:
            continue
        ctx = StepCtx(tokens=row, pos=cols, alphas=torch.ones(1, device=dev), step=i)
        if source.needs_live:
            hooks.arm(cols, record=True)
            _inner(model)(input_ids=row, use_cache=False)
            ctx.live = hooks.live_chunks(hooks.disarm())
        w = source.writes(ctx)
        for l, (da, dm) in w.items():
            s = acc.setdefault(l, [torch.zeros(hooks.d, device=dev), torch.zeros(hooks.d, device=dev)])
            if da is not None:
                s[0] += da[0].sum(0)
            s[1] += dm[0].sum(0)
        n += cols.numel()
    vecs = {}
    for l, (sa, sm) in acc.items():
        va, vm = sa / n, sm / n
        if normalize:
            k = rnorm[l] / (va + vm).norm().clamp_min(1e-12)
            va, vm = va * k, vm * k
        vecs[l] = (va, vm)
    return Constant(vecs)
