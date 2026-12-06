"""Shared pieces of the push-2 scripts (``scripts/concepts/x*.py``; notebook ``concept_tests_push2.md``).

* :class:`System`: the DiT (EMA) + its VAE + the frozen fp32 LM behind one ``LMTap``, plus the latent maps:
  real prompts → Ψ (records rounded to the training cache dtype → VAE μ → DiT coordinates) and DiT
  coordinates → records → r_b.
* Suffix conditions from real windows: ``suffix_tokens(window, T, m)``; m = −1 is the full window.
* Real-data sets: :func:`random_positions` (generic positions, for t_lo and floors).

Sampling is always the g* SDE (``concepts/edits.py``).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from specdec_af.concepts.edits import SAMPLER
from specdec_af.concepts.lm import LMTap, resid_from_record
from specdec_af.concepts.runs import decode_records
from specdec_af.concepts.system import expand, load_system, provenance
from specdec_af.concepts.velocity import CondVelocity, token_cond
from specdec_af.data.stream import TokenSequences
from specdec_af.evaluate import encode_traces
from specdec_af.models.family import SPEC

CACHE_DTYPE = torch.bfloat16 if SPEC.name == "llama32_1b" else torch.float16
SEQ_LEN = 256


class System:
    def __init__(self, ldm_checkpoint: str, device, *, with_lm: bool = True) -> None:
        self.sysd = load_system(ldm_checkpoint, device=device, with_lm=with_lm)
        self.dev = device
        self.ldm, self.ema, self.vae, self.cn, self.live = (self.sysd[k] for k in ("ldm", "ema", "vae", "chunk_norm", "live"))
        self.lm = self.sysd["lm"]
        self.tap = LMTap(self.lm) if self.lm is not None else None
        self.W = int(self.ema.cfg.ctx_len)
        self.n_blocks, self.d = self.live.n_tok, self.live.d

    def provenance(self, **kw) -> dict:
        return provenance(self.sysd, sampler=SAMPLER, cfg_w=1.0, **kw)

    # -- conditions -----------------------------------------------------------------------------------------
    def cv(self, tokens: list[list[int]], T) -> CondVelocity:
        """Suffix conditions (``tokens[i]`` = visible x_{T−m..T}; [] = null) at target positions ``T``."""
        return CondVelocity(self.ldm, self.ema, token_cond(tokens, T, W=self.W, device=self.dev))

    # -- latent maps ----------------------------------------------------------------------------------------
    @torch.no_grad()
    def psi(self, ids: Tensor, pos: Tensor) -> tuple[Tensor, Tensor]:
        """``(Ψ [B, n_blocks, d] DiT coordinates, raw records [B, n_blocks, D_CHUNK])`` at ``pos``."""
        rec = self.tap.records(ids.to(self.dev), pos.to(self.dev))
        rec = rec.to(CACHE_DTYPE).float()
        mu, _ = encode_traces(self.vae, self.cn, rec)
        return self.ldm.latents.encode(mu).float(), rec

    @torch.no_grad()
    def records(self, x: Tensor) -> Tensor:
        """DiT coordinates ``[B, n_blocks, d]`` → decoded records ``[B, n_blocks, D_CHUNK]``."""
        return decode_records(self.ldm, self.vae, x.to(self.dev))

    @torch.no_grad()
    def resid(self, x: Tensor, b: int) -> Tensor:
        """r_b rebuilt from the decoded latent."""
        return resid_from_record(self.records(x), b)


def suffix_tokens(window: np.ndarray, T: int, m: int, W: int = SEQ_LEN) -> list[int]:
    """Visible tokens x_{T−m..T} of one sequence (m = −1: the whole prefix x_{0..T}); at most the last W."""
    lo = 0 if m < 0 else max(0, T - m)
    return [int(x) for x in window[max(lo, T - W + 1):T + 1]]


def load_windows(tokens_dir, split: str, seqs: np.ndarray) -> np.ndarray:
    """``[n, 256]`` int64 windows of the given window ids (``TokenSequences``: Llama windows start with BOS)."""
    return TokenSequences(expand(tokens_dir) / f"{split}.npy", SEQ_LEN).seqs(np.asarray(seqs, dtype=np.int64))


def random_positions(tokens_dir, split: str, n: int, *, seed: int, p_min: int = 32, p_max: int = SEQ_LEN - 1,
                     max_seqs: int | None = None):
    """``(seq ids [n], T [n])``: n distinct sequences, one position each, T ~ U[p_min, p_max]."""
    n_seq = len(TokenSequences(expand(tokens_dir) / f"{split}.npy", SEQ_LEN))
    n_seq = n_seq if max_seqs is None else min(n_seq, max_seqs)
    rng = np.random.default_rng(seed)
    seqs = np.sort(rng.choice(n_seq, size=n, replace=False))
    return seqs, rng.integers(p_min, p_max + 1, size=n)


@torch.no_grad()
def psi_batched(S: System, windows: np.ndarray, T: np.ndarray, *, batch: int = 32, keep_rec=None):
    """Ψ for many (window, T) rows. ``keep_rec(rec, rows)``: optional callback on each batch's records."""
    out = []
    for b0 in range(0, len(T), batch):
        ids = torch.from_numpy(windows[b0:b0 + batch]).to(S.dev)
        pos = torch.from_numpy(np.asarray(T[b0:b0 + batch], dtype=np.int64)).to(S.dev)
        z, rec = S.psi(ids, pos)
        if keep_rec is not None:
            keep_rec(rec, slice(b0, b0 + len(pos)))
        out.append(z.cpu())
    return torch.cat(out)


@torch.no_grad()
def real_cells(S: System, tokens_dir, cells: list[list[int]], *, T0: int, band: int, n_max: int, seed: int,
               max_seqs: int | None = None, split: str = "val", with_resid: bool = False, batch: int = 32):
    """Real rows of each suffix cell (``cells[i]`` = x_{T−m..T}, m ≤ 4) with |T − T0| ≤ band, from one corpus scan.

    Returns ``(psi list of [n_i, n_blocks, d] CPU, resid list of [n_i, n_blocks + 1, d_model] CPU or None,
    counts)``. A cell with no matches gets an empty tensor. Rows are sampled uniformly (seeded) up to ``n_max``."""
    from specdec_af.concepts import patterns as pt
    last = sorted({c[-1] for c in cells})
    cols = list(range(max(0, T0 - band), min(SEQ_LEN - 1, T0 + band) + 1))
    m = pt.scan(str(expand(tokens_dir) / f"{split}.npy"), last, cols, max_seqs=max_seqs)
    tok_of = np.asarray(last)[m.w] if len(m) else np.zeros(0, np.int64)
    rng = np.random.default_rng(seed)
    psis, resids, counts = [], [], []
    for c in cells:
        k = len(c)
        sel = (tok_of == c[-1])
        if k > 1:
            sel &= (m.suffix[:, -k:] == np.asarray(c)[None]).all(1)
        idx = np.nonzero(sel)[0]
        counts.append(int(len(idx)))
        if len(idx) > n_max:
            idx = np.sort(rng.choice(idx, size=n_max, replace=False))
        if not len(idx):
            psis.append(torch.zeros(0, S.n_blocks, S.d))
            resids.append(None)
            continue
        win = load_windows(tokens_dir, split, m.seq[idx])
        T = m.T[idx].astype(np.int64)
        psis.append(psi_batched(S, win, T, batch=batch))
        if with_resid:
            rs = []
            for b0 in range(0, len(T), batch):
                _, r = S.tap.run(torch.from_numpy(win[b0:b0 + batch]).to(S.dev),
                                 torch.from_numpy(T[b0:b0 + batch]).to(S.dev))
                rs.append(r.cpu())
            resids.append(torch.cat(rs))
        else:
            resids.append(None)
    return psis, resids, counts


def moment_gap(a: torch.Tensor, b: torch.Tensor, nb: int) -> dict:
    """Per-block effect sizes behind a C2ST AUC: E‖a‖²/E‖b‖² and the mean shift ‖ā − b̄‖² / (tr Cov(b) / n_b-dim)."""
    a, b = a.view(len(a), nb, -1).double(), b.view(len(b), nb, -1).double()
    sq = (a.pow(2).sum(-1).mean(0) / b.pow(2).sum(-1).mean(0))
    var_a, var_b = a.var(0).sum(-1), b.var(0).sum(-1)
    shift = (a.mean(0) - b.mean(0)).pow(2).sum(-1) / var_b
    return {"sqnorm_ratio": sq.tolist(), "var_ratio": (var_a / var_b).tolist(), "mean_shift_over_var": shift.tolist()}
