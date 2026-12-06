"""Small statistics helpers shared by the eval suites."""
from __future__ import annotations

import math

import torch
from torch import Tensor


def bootstrap_ci(x: Tensor, *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> list[float]:
    """Percentile bootstrap CI ``[lo, hi]`` of the mean of a 1-D sample (NaNs dropped).
    ``[nan, nan]`` when fewer than two finite values remain."""
    x = x.detach().double().flatten().cpu()
    x = x[torch.isfinite(x)]
    if x.numel() < 2:
        return [math.nan, math.nan]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, x.numel(), (n_boot, x.numel()), generator=g)
    means = x[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return [lo, hi]


def cluster_bootstrap(num: Tensor, den: Tensor | None = None, *, n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0, fn=None) -> dict:
    """Sequence-cluster bootstrap of a ratio of sums (Field & Welsh 2007; Miller 2024, arXiv 2411.00640).

    ``num [S]`` / ``den [S]`` are per-sequence (cluster) sums, e.g. the summed per-token ΔCE of each sequence and its
    token count; the estimate is ``sum(num) / sum(den)`` (``den`` None = one unit per sequence, i.e. a mean over
    sequences). Whole sequences are resampled with replacement, so within-sequence correlation is respected. A
    paired difference is bootstrapped by passing per-sequence sums of the *per-token difference* (the treated and
    the clean run share sequences). ``fn`` (optional) maps the resampled estimate to the reported scale (e.g.
    ``math.exp`` for a PPL ratio from ΔCE); it must be monotone. Sequences with ``den == 0`` are kept (they add
    nothing). Returns ``{"est", "lo", "hi", "se", "n_clusters"}``; NaN when fewer than 2 clusters.
    """
    num = num.detach().double().flatten().cpu()
    den = torch.ones_like(num) if den is None else den.detach().double().flatten().cpu()
    ok = torch.isfinite(num) & torch.isfinite(den)
    num, den = num[ok], den[ok]
    S = num.numel()
    f = fn or (lambda v: v)
    if S < 2 or float(den.sum()) == 0:
        return {"est": math.nan, "lo": math.nan, "hi": math.nan, "se": math.nan, "n_clusters": int(S)}
    est = float(num.sum() / den.sum())
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, n_boot, 256):  # chunks keep the [n_boot, S] index small for big S
        idx = torch.randint(0, S, (min(256, n_boot - s), S), generator=g)
        out.append(num[idx].sum(1) / den[idx].sum(1).clamp_min(1e-300))
    bs = torch.cat(out)
    lo, hi = torch.quantile(bs, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return {"est": f(est), "lo": f(lo), "hi": f(hi), "se": float(bs.std()), "n_clusters": int(S)}


def cluster_bootstrap_stat(cols: Tensor, f, *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Cluster bootstrap of any statistic of column sums: ``cols [S, k]`` per-sequence sums (e.g. Σ CE treated,
    Σ CE clean, token count), ``f(sums [n, k]) -> [n]`` (e.g. ΔPPL = exp(c0/c2) - exp(c1/c2)). Rows with a
    non-finite entry are dropped. Returns ``{"est", "lo", "hi", "se", "n_clusters"}``."""
    cols = cols.detach().double().cpu()
    cols = cols[torch.isfinite(cols).all(1)]
    S = cols.shape[0]
    if S < 2:
        return {"est": math.nan, "lo": math.nan, "hi": math.nan, "se": math.nan, "n_clusters": int(S)}
    est = float(f(cols.sum(0, keepdim=True))[0])
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, n_boot, 256):
        idx = torch.randint(0, S, (min(256, n_boot - s), S), generator=g)
        out.append(f(cols[idx].sum(1)))
    bs = torch.cat(out)
    bs = bs[torch.isfinite(bs)]
    lo, hi = torch.quantile(bs, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return {"est": est, "lo": lo, "hi": hi, "se": float(bs.std()), "n_clusters": int(S)}
