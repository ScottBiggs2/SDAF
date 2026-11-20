"""rev-8 LDM data layer: latent sources + condition masking (plan Stage 1).

Two latent sources yield the *same* raw batch dict, so the masking code, the
z-source and the training loop are shared:

  - :class:`StaticLatentBatches` over a :class:`LatentTable` (the 500k rev7B
    export; debugging fallback, overfit smoke, and every eval).
  - :class:`~specdec_af.data.stream.StreamingLatentBatches` (default, D8):
    fresh positions encoded by the frozen VAE on the fly.

Raw batch: ``mu``, ``logvar`` ``[B, 12, d]`` float32, ``seq_tokens [B, L]``
long (the position's whole source sequence), ``pos [B]`` long (= T),
``seq_id [B]`` long (global sequence index). Both sources follow the
``set_epoch(e, skip_batches)`` / ``__iter__`` / ``batches_per_epoch``
interface, and :func:`condition_batch` draws all its randomness from a
generator keyed by ``(seed, epoch, batch_in_epoch)``, so a batch is a pure
function of the training loop's cursor and resume is exact with no RNG state.

:class:`ConditionSampler` (D1, D11, D12) builds the ``W``-token window ending
at T (``seq[T-W+1 .. T]``; slots before the sequence start are [MASK]; nothing
after T ever enters) and one of the masks below. D18: ``W`` is locked to GPT-2's
context (``W = seq_len``, :func:`resolve_window`), so the window holds every
token Z_T depends on; pre-start slots are "absent" (the DiT masks them out of
attention), never "hidden".

  - ``null``   — every slot [MASK], incl. x_T → unconditional E (the DiT also
                 drops T for these, see :mod:`.dit`);
  - ``suffix`` — visible = ``x_{T-m} .. x_T``, m from the configured mixture
                 (m = 0: only x_T);
  - ``holes``  — full window, each slot except x_T masked i.i.d. at r ~ U(lo, hi);
  - ``spans``  — the window cut into ``n_spans`` equal contiguous spans (slot
                 coordinates, i.e. relative to T), each visible i.i.d. with
                 prob. ``span_p``, x_T always visible. Trains the whole 2^n_spans
                 sub-lattice for the concept-algebra work; **off by default**
                 (``p_spans = 0`` draws no extra randomness, so default batches
                 are unchanged).

[MASK] means "unknown to the generator", not "absent from GPT-2's input":
Z_T is always the trace of the full real context (marginalization, §2.1).

z-source (D13, D14): ``mu`` or ``sample`` (μ + exp(½·logvar)·ε, fresh per
draw), in the VAE's raw coordinates — no standardization anywhere.

Halves (D15): ``half ∈ {all, A, B}`` keeps even / odd global sequence ids
(:func:`half_mask`; the stream applies the same mask in its ``SequencePlan``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from specdec_af.data.dataset import PositionSet, list_shards, read_split
from specdec_af.models.family import SPEC

# The [MASK] slot id. GPT-2: one past the vocabulary (MDLM's extra row). Llama-3: a reserved special token
# (never in text); the conditioner maps it to a separate learned vector, never to the (frozen) table row.
MASK_ID = 50257 if SPEC.name == "gpt2" else 128002
REGIMES = ("null", "suffix", "holes", "spans")
NULL, SUFFIX, HOLES, SPANS = 0, 1, 2, 3
_TAG_STATIC_SHUFFLE, _TAG_CONDITION = 10, 11


def half_mask(seq_ids: np.ndarray, half: str) -> np.ndarray:
    """Bool mask over ``seq_ids``: ``all`` → all, ``A`` → even ids, ``B`` → odd ids."""
    seq_ids = np.asarray(seq_ids)
    if half == "all":
        return np.ones(seq_ids.shape, dtype=bool)
    if half in ("A", "B"):
        return seq_ids % 2 == (0 if half == "A" else 1)
    raise ValueError(f"half={half!r}; expected 'all', 'A' or 'B'")


def batch_generator(seed: int, tag: int, *keys: int) -> torch.Generator:
    """CPU generator that is a pure function of ``(seed, tag, *keys)``."""
    s = int(np.random.default_rng([int(seed), int(tag), *map(int, keys)]).integers(2**62))
    return torch.Generator().manual_seed(s)


# ----------------------------------------------------------------------
# Static source: the latent export
# ----------------------------------------------------------------------

class LatentTable:
    """The rev7B latent export in RAM + a token table built from the cache shards.

    ``mu`` / ``logvar`` stay fp16 numpy (≈1.5 GB each at 500k); batches are
    converted to float32 on gather. ``tokens[token_row[i]]`` is row ``i``'s
    whole source sequence (from its shard's ``seq_tokens.npy``).
    """

    def __init__(self, latents_dir: Path | str, cache_dir: Path | str, *, mmap: bool = False) -> None:
        self.latents_dir, self.cache_dir = Path(latents_dir), Path(cache_dir)
        self.index = json.loads((self.latents_dir / "index.json").read_text())
        mode = "r" if mmap else None
        self.mu = np.load(self.latents_dir / "mu.npy", mmap_mode=mode)
        self.logvar = np.load(self.latents_dir / "logvar.npy", mmap_mode=mode)
        ld = lambda n: np.load(self.latents_dir / f"{n}.npy")  # noqa: E731
        self.shard_idx, self.pos_seq_idx = ld("shard_idx"), ld("pos_seq_idx")
        self.seq_global_idx, self.pos, self.is_val = ld("seq_global_idx"), ld("pos").astype(np.int64), ld("is_val")
        self.n = int(self.mu.shape[0])

        shards = {int(s.name.split("_")[1]): s for s in list_shards(self.cache_dir)}
        toks, offset, row0 = [], {}, 0
        for r in self.index["shards"]:
            uid = int(r["shard"].split("_")[1])
            st = np.load(shards[uid] / "seq_tokens.npy")
            offset[uid] = row0
            row0 += st.shape[0]
            toks.append(st)
        self.tokens = np.concatenate(toks)  # [N_seq_total, L] int32
        self.token_row = np.array([offset[int(u)] for u in self.shard_idx], dtype=np.int64) + self.pos_seq_idx
        self.seq_len = int(self.tokens.shape[1])

    def train_rows(self, *, half: str = "all", max_rows: int | None = None) -> np.ndarray:
        rows = np.flatnonzero(~self.is_val & half_mask(self.seq_global_idx, half))
        return rows[:max_rows] if max_rows is not None else rows

    def eval_rows(self, n_positions: int | None = 5000, *, val_shards: int | None = None) -> np.ndarray:
        """Export rows of the VAE report's fixed val set: the first ``n_positions``
        positions of the pinned val shards (:class:`PositionSet` order). Hard error
        if the export and the cache disagree on any row."""
        _, val = read_split(self.cache_dir, val_shards)
        ps = PositionSet(val, max_positions=n_positions)
        start = {r["shard"]: r["start"] for r in self.index["shards"]}
        rows = np.array([start[ps.shards[si].name] + r for si, r in ps.index], dtype=np.int64)
        want = np.flatnonzero(self.is_val)[:len(rows)]
        if not np.array_equal(rows, want):
            raise ValueError("export val rows do not match the cache's PositionSet order")
        uids = np.array([int(ps.shards[si].name.split("_")[1]) for si, _ in ps.index])
        if not np.array_equal(self.shard_idx[rows], uids):
            raise ValueError("export shard_idx disagrees with the cache val shards")
        return rows

    def raw_batch(self, rows: np.ndarray, device: torch.device | str = "cpu") -> dict:
        rows = np.asarray(rows, dtype=np.int64)
        f = lambda a: torch.from_numpy(np.asarray(a[rows], dtype=np.float32)).to(device)  # noqa: E731
        return {
            "mu": f(self.mu), "logvar": f(self.logvar),
            "seq_tokens": torch.from_numpy(self.tokens[self.token_row[rows]].astype(np.int64)).to(device),
            "pos": torch.from_numpy(self.pos[rows]).to(device),
            "seq_id": torch.from_numpy(self.seq_global_idx[rows].astype(np.int64)).to(device),
            "row": torch.from_numpy(rows).to(device),
        }


class StaticLatentBatches:
    """Shuffled batches over table ``rows``; epoch ``e`` = permutation ``rng([seed, tag, e])``
    (remainder dropped). Same interface as the stream consumers. DDP: ``batch_size`` is per rank and global batch ``i`` is
    ``perm[i·B·world : (i+1)·B·world]``, rank ``r`` taking its contiguous ``B`` rows; ``world = 1`` is the
    single-process order exactly."""

    def __init__(self, table: LatentTable, rows: np.ndarray, *, batch_size: int, seed: int,
                 device: torch.device | str = "cpu", rank: int = 0, world: int = 1) -> None:
        self.table, self.rows = table, np.asarray(rows, dtype=np.int64)
        self.batch_size, self.seed, self.device = int(batch_size), int(seed), device
        self.rank, self.world = int(rank), int(world)
        self.batches_per_epoch = len(self.rows) // (self.batch_size * self.world)
        if self.batches_per_epoch < 1:
            raise ValueError(f"{len(self.rows)} rows < global batch {self.batch_size * self.world}")
        self.n_items = len(self.rows)
        self.epoch, self.skip_batches = 0, 0

    def __len__(self) -> int:
        return self.batches_per_epoch - min(self.skip_batches, self.batches_per_epoch)

    def set_epoch(self, epoch: int, skip_batches: int = 0) -> None:
        self.epoch, self.skip_batches = int(epoch), int(skip_batches)

    def __iter__(self):
        perm = np.random.default_rng([self.seed, _TAG_STATIC_SHUFFLE, self.epoch]).permutation(len(self.rows))
        bs, gb = self.batch_size, self.batch_size * self.world
        for i in range(self.skip_batches, self.batches_per_epoch):
            lo = i * gb + self.rank * bs
            yield self.table.raw_batch(self.rows[perm[lo:lo + bs]], self.device)


# ----------------------------------------------------------------------
# Condition masking
# ----------------------------------------------------------------------

@dataclass
class ConditionConfig:
    W: int | None = None     # D18: None until resolve_window ties it to seq_len
    mask_id: int = MASK_ID
    p_null: float = 0.10
    p_suffix: float = 0.75
    p_holes: float = 0.15
    p_spans: float = 0.0     # off by default (lattice experiments only)
    m_mixture: list = field(default_factory=lambda: [[0, 0, 0.15], [1, 8, 0.45], [9, -2, 0.25], [-1, -1, 0.15]])
    holes_rate: list = field(default_factory=lambda: [0.0, 0.5])
    n_spans: int = 8
    span_p: float = 0.5

    def __post_init__(self) -> None:
        if SPEC.name != "gpt2" and not 0 <= self.mask_id < SPEC.vocab_size:
            raise ValueError(f"condition.mask_id={self.mask_id} outside the {SPEC.name} vocabulary "
                             f"[0, {SPEC.vocab_size})")

    @classmethod
    def from_dict(cls, d: dict | None) -> "ConditionConfig":
        return cls(**(d or {}))


def resolve_window(condition: dict | None, seq_len: int) -> dict:
    """D18: lock the condition window to GPT-2's context, ``W = seq_len``. An explicit ``W`` must agree."""
    condition = dict(condition or {})
    W = condition.get("W")
    if W is not None and int(W) != int(seq_len):
        raise ValueError(f"condition.W={W} != seq_len={seq_len}; the window is locked to GPT-2's context (D18)")
    condition["W"] = int(seq_len)
    return condition


class ConditionSampler:
    """Batched window + mask draws (vectorized; randomness from a CPU generator)."""

    def __init__(self, cfg: ConditionConfig) -> None:
        self.cfg = cfg
        if cfg.W is None:
            raise ValueError("condition.W is unresolved; train_ldm locks it to seq_len (resolve_window, D18)")
        p = np.array([cfg.p_null, cfg.p_suffix, cfg.p_holes, cfg.p_spans], dtype=np.float64)
        if (p < 0).any() or abs(p.sum() - 1) > 1e-6:
            raise ValueError(f"regime probabilities must sum to 1; got {p.tolist()}")
        self._p_cum = torch.tensor(np.cumsum(p)[:3], dtype=torch.float64)
        W = cfg.W
        if not 1 <= cfg.n_spans <= W:
            raise ValueError(f"n_spans={cfg.n_spans} outside [1, W={W}]")
        # span id per slot: equal contiguous spans (the last absorbs the remainder when n_spans ∤ W)
        self._span_of = (torch.arange(W) // (W // cfg.n_spans)).clamp(max=cfg.n_spans - 1)
        # Negative bounds count from W (-1 = W-1 = full window, -2 = W-2, ...), so the bins follow the
        # locked W (D18). Bin tops past W-1 are clipped (small W in tests), bottoms past it are an error.
        bins = [(W + int(lo) if lo < 0 else int(lo), W + int(hi) if hi < 0 else min(int(hi), W - 1), float(w))
                for lo, hi, w in cfg.m_mixture]
        if any(not 0 <= lo <= hi for lo, hi, _ in bins):
            raise ValueError(f"m_mixture bins must lie in [0, W-1={W - 1}]; got {bins}")
        self._m_lo = torch.tensor([b[0] for b in bins])
        self._m_hi = torch.tensor([b[1] for b in bins])
        w = torch.tensor([b[2] for b in bins], dtype=torch.float64)
        self._m_w = w / w.sum()

    def window(self, seq_tokens: Tensor, pos: Tensor) -> tuple[Tensor, Tensor]:
        """``(ids [B, W], in_seq [B, W])``: tokens ``seq[T-W+1 .. T]``, [MASK] before the sequence start."""
        W = self.cfg.W
        src = pos[:, None] - (W - 1) + torch.arange(W, device=pos.device)
        in_seq = src >= 0
        ids = torch.gather(seq_tokens, 1, src.clamp(min=0))
        return torch.where(in_seq, ids, torch.full_like(ids, self.cfg.mask_id)), in_seq

    def draw_m(self, B: int, g: torch.Generator) -> Tensor:
        k = torch.multinomial(self._m_w, B, replacement=True, generator=g)
        span = (self._m_hi - self._m_lo + 1)[k]
        return self._m_lo[k] + (torch.rand(B, generator=g, dtype=torch.float64) * span).long().clamp(max=span - 1)

    def sample(self, seq_tokens: Tensor, pos: Tensor, *, generator: torch.Generator,
               regime: str | None = None, m: int | None = None, holes_rate: float | None = None,
               span_set=None) -> dict:
        """Condition for a batch. ``regime`` / ``m`` / ``holes_rate`` / ``span_set`` (visible span
        indices, for ``spans``) fix the draw (eval mode).

        Returns ``ids [B, W]`` (masked slots = [MASK]), ``visible [B, W]`` bool,
        ``regime [B]`` (0 null / 1 suffix / 2 holes / 3 spans), ``m [B]`` (−1 for
        null / holes / spans), ``T [B]``. All on ``seq_tokens.device``.
        """
        dev, W, B = seq_tokens.device, self.cfg.W, seq_tokens.shape[0]
        g = generator
        if (seq_tokens == self.cfg.mask_id).any():
            raise ValueError(f"mask_id={self.cfg.mask_id} occurs in the token stream; pick a reserved id that does not")
        ids, in_seq = self.window(seq_tokens, pos)
        if regime is None:
            u = torch.rand(B, generator=g, dtype=torch.float64)
            reg = (u[:, None] >= self._p_cum[None, :]).long().sum(1)
        else:
            reg = torch.full((B,), REGIMES.index(regime), dtype=torch.long)
        if m is None:
            m_draw = self.draw_m(B, g)
        else:
            if not 0 <= m <= W - 1:
                raise ValueError(f"m={m} outside [0, W-1={W - 1}]")
            m_draw = torch.full((B,), int(m), dtype=torch.long)
        lo, hi = self.cfg.holes_rate
        r = (torch.full((B,), float(holes_rate), dtype=torch.float64) if holes_rate is not None
             else lo + (hi - lo) * torch.rand(B, generator=g, dtype=torch.float64))
        keep = torch.rand(B, W, generator=g, dtype=torch.float64) >= r[:, None]

        j = torch.arange(W)
        last = (j == W - 1)[None, :]
        vis_suffix = j[None, :] >= (W - 1 - m_draw)[:, None]
        vis_holes = keep | last
        visible = torch.where((reg == SUFFIX)[:, None], vis_suffix,
                              torch.where((reg == HOLES)[:, None], vis_holes, torch.zeros_like(vis_suffix)))
        # Spans draw randomness only when the regime is in use, so p_spans = 0 leaves the stream unchanged.
        if span_set is not None or (reg == SPANS).any():
            n = self.cfg.n_spans
            if span_set is not None:
                on = torch.zeros(n, dtype=torch.bool)
                on[list(span_set)] = True
                on = on[None].expand(B, n)
            else:
                on = torch.rand(B, n, generator=g, dtype=torch.float64) < self.cfg.span_p
            vis_spans = on[:, self._span_of] | last
            visible = torch.where((reg == SPANS)[:, None], vis_spans, visible)
        visible = visible.to(dev) & in_seq
        reg, m_out = reg.to(dev), torch.where(reg == SUFFIX, m_draw, torch.full_like(m_draw, -1)).to(dev)
        return {"ids": torch.where(visible, ids, torch.full_like(ids, self.cfg.mask_id)),
                "visible": visible, "regime": reg, "m": m_out, "T": pos.clone()}


def z_from(raw: dict, z_source: str, generator: torch.Generator) -> Tensor:
    """Training target z₀ in raw VAE coordinates (D13): μ, or a fresh posterior sample (D14)."""
    mu = raw["mu"]
    if z_source == "mu":
        return mu
    if z_source == "sample":
        eps = torch.randn(mu.shape, generator=generator).to(mu.device)
        return mu + (0.5 * raw["logvar"]).exp() * eps
    raise ValueError(f"z_source={z_source!r}; expected 'mu' or 'sample'")


def condition_batch(raw: dict, sampler: ConditionSampler, *, z_source: str, seed: int,
                    epoch: int, batch_in_epoch: int, tag: int = _TAG_CONDITION, rank: int = 0, **fixed) -> dict:
    """Raw batch → ``{z0, ids, visible, T, regime, m, ...provenance}``; a pure function of the cursor
    (``tag`` separates independent streams, e.g. the fixed val conditions; DDP ranks > 0 add their rank to
    the key so ranks draw independent conditions, rank 0 is the single-process draw)."""
    g = batch_generator(seed, tag, epoch, batch_in_epoch, *((rank,) if rank else ()))
    cond = sampler.sample(raw["seq_tokens"], raw["pos"], generator=g, **fixed)
    out = {"z0": z_from(raw, z_source, g), **cond, "seq_id": raw["seq_id"]}
    if "row" in raw:
        out["row"] = raw["row"]
    return out


# ----------------------------------------------------------------------
# Stream source
# ----------------------------------------------------------------------

def build_stream_batches(cfg, cache_dir: Path | str, *, device, gpt2=None, expect_d_latent: int | None = None,
                         rank: int = 0, world: int = 1):
    """``(StreamingLatentBatches, producer)`` for an :class:`~specdec_af.ldm.train_ldm.LDMTrainConfig`:
    live GPT-2 → frozen VAE (``cfg.vae_checkpoint``) on ``device``, val sequences excluded,
    restricted to ``cfg.train_half``. ``cfg.stream`` = :func:`~specdec_af.data.stream.stream_cfg_from`.
    DDP: each rank builds its own producer and consumer (``rank`` / ``world`` → ``StreamingLatentBatches``);
    ``cfg.batch_size`` is per rank."""
    from specdec_af.data.stream import STREAM_DEFAULTS, StreamingLatentBatches, TokenSequences, build_producer
    from specdec_af.training.checkpoint import load_vae_checkpoint

    scfg = {**STREAM_DEFAULTS, **(cfg.stream or {})}
    if not scfg["tokens_path"]:
        raise ValueError("stream.tokens_path is not set")
    if not cfg.vae_checkpoint:
        raise ValueError("data_source='stream' needs vae_checkpoint (the frozen encoder)")
    n_seq = len(TokenSequences(scfg["tokens_path"], scfg["seq_len"]))
    include = None if cfg.train_half == "all" else half_mask(np.arange(n_seq), cfg.train_half)
    loaded = load_vae_checkpoint(cfg.vae_checkpoint, device=device)
    if expect_d_latent is not None and loaded["vae"].d_latent != expect_d_latent:
        raise ValueError(f"vae_checkpoint d_latent={loaded['vae'].d_latent} != latent export d_latent="
                         f"{expect_d_latent}; the DiT is sized from the export")
    producer = build_producer(scfg, cache_dir, device=device, gpt2=gpt2, include=include)
    kw = {}
    if world > 1:   # thin shim: the data package's consumer takes rank / world; fail loudly if it does not yet
        import inspect
        if "rank" not in inspect.signature(StreamingLatentBatches.__init__).parameters:
            raise NotImplementedError("StreamingLatentBatches has no rank/world kwargs yet (data package)")
        kw = {"rank": rank, "world": world}
    src = StreamingLatentBatches(producer, loaded["vae"], loaded["chunk_norm"], batch_size=cfg.batch_size,
                                 seed=int(scfg["seed"]), chunks_per_buffer=int(scfg["latent_chunks_per_buffer"]), **kw)
    print(f"stream: {len(producer.plan.train_ids)} train sequences (half={cfg.train_half}, "
          f"val excluded {producer.plan.exclude}), {producer.plan.chunks_per_pass} chunks/pass", flush=True)
    return src, producer


def describe_condition(ids: Tensor, visible: Tensor, tokenizer, *, mask: str = "[M]") -> str:
    """One window as text with [MASK] slots shown (for logs / Gate-1 examples)."""
    return "".join(tokenizer.decode([int(t)]) if v else mask for t, v in zip(ids.tolist(), visible.tolist()))
