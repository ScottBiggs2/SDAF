"""Steering hooks and the KV-cached generation loop (Llama family).

Plan / notebook: ``steering_plan_1204.md`` (repo root).

A steering *write* at block ``l`` is a pair ``(da, dm)`` of ``[B, n, d]`` nudges added to the outputs of ``o_proj``
(the attention write a_l) and ``down_proj`` (the MLP write m_l) at the acted-on columns of the current forward. The
nudge goes in at the module output, so everything downstream (the block's MLP for ``da``, later blocks, later
positions through K/V) is recomputed by the model. A residual-stream vector v at the output of block l (DiffMean,
GLP) is ``dm = v``: the block output is ``r_in + a + m``, so adding to m is adding to the residual. ``mode="sub"``
writes overwrite instead of add (whole-write substitution, the control).

Generation runs with the HF KV cache: each step is a length-1 forward at the new position, which the hooks act on.
Sources that need the *live* trace at the acted-on positions (tangent nudges, projections, path steering) get it
from a probe forward (same cache, no writes) whose cache entries are then cropped, so the steered forward sees the
same prefix state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import torch
from torch import Tensor

from specdec_af.analysis.substitution import _block_modules, _blocks, _final_norm, _inner
from specdec_af.models.chunk_index import D_CHUNK, SLOT_NAMES, SLOT_OFFSETS
from specdec_af.models.family import SPEC
from specdec_af.utils.precision import readout

WRITE_SLOTS = {"attn_proj_out": 0, "mlp_proj_out": 1}


@dataclass
class StepCtx:
    """What a source sees at one forward: ``tokens [B, t]`` (the full rows, the current input included),
    ``pos [n]`` absolute positions acted on (shared by all rows), ``alphas [B]`` per-row strength, ``step``,
    and (if the source asked for it) the live chunks ``live [B, n, L, D_CHUNK]`` of an unsteered probe pass, plus
    ``live_steered`` from a second probe with the source's ``probe_writes(ctx)`` applied (projection sources)."""
    tokens: Tensor
    pos: Tensor
    alphas: Tensor
    step: int
    live: Tensor | None = None
    live_steered: Tensor | None = None   # probe pass with the source's ``probe_writes`` applied (if it has them)


class Source(Protocol):
    needs_live: bool
    mode: str           # "add" or "sub"

    def writes(self, ctx: StepCtx) -> dict[int, tuple[Tensor | None, Tensor | None]]: ...


class SteerHooks:
    """Forward hooks on a frozen fp32 Llama: record module outputs / residuals at the acted-on columns, and apply
    writes there. Inactive (``mode = off``) outside :meth:`active`."""

    def __init__(self, model) -> None:
        if SPEC.name != "llama32_1b":
            raise RuntimeError("steering is Llama-only: export SPECDEC_FAMILY=llama32_1b")
        if next(model.parameters()).dtype != torch.float32:
            raise ValueError("the steered model must be fp32 (writes are added in the model's dtype)")
        self.model = model
        self.L = len(_blocks(model))
        self.d = int(model.config.hidden_size)
        self.norm = _final_norm(model)
        self.st: dict = {"mode": "off"}
        self._h = []
        for l, block in enumerate(_blocks(model)):
            for name, mod in _block_modules(model, l).items():
                self._h.append(mod.register_forward_hook(self._mod_hook(l, name)))
            self._h.append(block.register_forward_pre_hook(self._pre_hook(l), with_kwargs=True))
            self._h.append(block.register_forward_hook(self._post_hook(l)))

    def remove(self) -> None:
        for h in self._h:
            h.remove()
        self._h = []

    # -- hooks --------------------------------------------------------------------------------------------------
    def _mod_hook(self, l: int, name: str):
        def hook(_m, _i, out):
            st = self.st
            if st["mode"] == "off":
                return None
            cols = st["cols"]
            w = st.get("writes", {}).get(l)
            new = None
            if w is not None and name in WRITE_SLOTS and w[WRITE_SLOTS[name]] is not None:
                new = out.clone()
                val = w[WRITE_SLOTS[name]].to(out.dtype)
                if st["wmode"] == "add":
                    new[:, cols] = new[:, cols] + val
                else:
                    new[:, cols] = val
                out = new
            if st["record"]:
                st["out"][(l, name)] = out[:, cols].float()
            return new
        return hook

    def _pre_hook(self, l: int):
        def hook(_m, args, kwargs):
            st = self.st
            if st["mode"] != "off" and st["record"]:
                hs = args[0] if args else kwargs["hidden_states"]
                st["rin"][l] = hs[:, st["cols"]].float()
            return None
        return hook

    def _post_hook(self, l: int):
        def hook(_m, _i, out):
            st = self.st
            if st["mode"] != "off" and st["record"]:
                hs = out[0] if isinstance(out, tuple) else out
                st["rout"][l] = hs[:, st["cols"]].float()
            return None
        return hook

    # -- control ------------------------------------------------------------------------------------------------
    def arm(self, cols: Tensor, *, writes: dict | None = None, wmode: str = "add", record: bool = True) -> None:
        self.st = {"mode": "on", "cols": cols, "writes": writes or {}, "wmode": wmode, "record": record,
                   "out": {}, "rin": {}, "rout": {}}

    def disarm(self) -> dict:
        st, self.st = self.st, {"mode": "off"}
        return st

    def live_chunks(self, st: dict) -> Tensor:
        """``[B, n, L, D_CHUNK]`` trace chunks at the recorded columns (post-write values)."""
        any_out = st["out"][(0, "attn_proj_out")]
        B, n = any_out.shape[:2]
        c = torch.zeros(B, n, self.L, D_CHUNK, device=any_out.device)
        for l in range(self.L):
            for slot in SLOT_NAMES:
                if slot in ("boundary_in", "boundary_out"):
                    continue
                s, e = SLOT_OFFSETS[slot]
                c[:, :, l, s:e] = torch.cat([st["out"][(l, h)] for h in SPEC.sources(slot)], -1)
        s, e = SLOT_OFFSETS["boundary_in"]
        c[:, :, 0, s:e] = st["rin"][0]
        s, e = SLOT_OFFSETS["boundary_out"]
        with torch.no_grad():
            c[:, :, -1, s:e] = self.norm(st["rout"][self.L - 1]).float()
        return c


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------

class Recorder(Protocol):
    def add(self, step: int, pos: Tensor, tokens: Tensor, st: dict, hooks: SteerHooks) -> None: ...


@dataclass
class GenConfig:
    n_new: int = 128
    steer_from: int | None = None     # first acted-on position (default: prompt_len - 1, the "generation" positions)
    min_pos: int = 32                 # never act below this position (the DiT never saw p < 32)
    max_pos: int = 255                # the DiT's last position (T_embed); acting past it is refused
    temperature: float = 0.0          # 0 = greedy
    seed: int = 0
    eos_ids: tuple = (128001, 128008, 128009)
    stop_at_eos: bool = True


@torch.no_grad()
def _probe(model, hooks: SteerHooks, cols: Tensor, inp: Tensor, cache, start: int, writes: dict | None) -> Tensor:
    """One forward of ``inp`` with optional additive ``writes``; returns the live chunks at ``cols`` and crops the
    cache back to ``start`` (``cache=None``: no cache, ``inp`` is the full rows)."""
    hooks.arm(cols, writes=writes, wmode="add", record=True)
    if cache is None:
        _inner(model)(input_ids=inp, use_cache=False)
    else:
        _inner(model)(input_ids=inp, past_key_values=cache, use_cache=True)
    st = hooks.disarm()
    if cache is not None:
        cache.crop(start)
    return hooks.live_chunks(st)


@torch.no_grad()
def generate(model, hooks: SteerHooks, prompt: Tensor, alphas: Tensor, source: Source | None, cfg: GenConfig,
             recorder: Recorder | None = None) -> dict:
    """Continue one prompt ``[P]`` in ``B = len(alphas)`` rows (row i at strength ``alphas[i]``), with the KV cache.

    Every forward acts on its positions ``p`` with ``steer_from <= p <= max_pos`` and ``p >= min_pos``. ``source =
    None`` is the clean teacher. Returns ``{tokens [B, n_new], finished [B]}`` (tokens after EOS are kept but
    ``finished`` marks the step; text decoders cut at EOS).
    """
    from transformers import DynamicCache
    dev = next(model.parameters()).device
    B, P = alphas.shape[0], prompt.shape[0]
    alphas = alphas.to(dev)
    steer_from = P - 1 if cfg.steer_from is None else cfg.steer_from
    if source is not None and P + cfg.n_new - 2 > cfg.max_pos:   # last forward reads position P + n_new - 2
        raise ValueError(f"prompt {P} + n_new {cfg.n_new} runs past max_pos={cfg.max_pos}; shorten n_new")
    cur = prompt.to(dev)[None].expand(B, P).contiguous()
    cache = DynamicCache()
    inp, start = cur, 0
    # one generator per row, all seeded alike: rows (and runs of other methods) share their sampling noise, so an
    # alpha = 0 row reproduces the clean run exactly (common random numbers across the strength grid)
    gens = [torch.Generator(device="cpu").manual_seed(cfg.seed) for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool)
    for step in range(cfg.n_new):
        n_in = inp.shape[1]
        positions = torch.arange(start, start + n_in, device=dev)
        act = (positions >= max(steer_from, cfg.min_pos)) & (positions <= cfg.max_pos)
        cols = act.nonzero().squeeze(-1)
        writes, wmode = None, "add"
        if source is not None and cols.numel():
            ctx = StepCtx(tokens=cur, pos=positions[cols], alphas=alphas, step=step)
            if source.needs_live:
                ctx.live = _probe(model, hooks, cols, inp, cache, start, None)
                pw = getattr(source, "probe_writes", None)
                if pw is not None:
                    ctx.live_steered = _probe(model, hooks, cols, inp, cache, start, pw(ctx))
            writes, wmode = source.writes(ctx), source.mode
        rec = recorder is not None and cols.numel() > 0
        if cols.numel() and (writes or rec):
            hooks.arm(cols, writes=writes, wmode=wmode, record=rec)
        h = _inner(model)(input_ids=inp, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        if hooks.st["mode"] != "off":
            st = hooks.disarm()
            if rec:
                recorder.add(step, positions[cols], cur, st, hooks)
        logits = readout(model.lm_head, h).float()
        if cfg.temperature > 0:
            probs = torch.softmax(logits.double() / cfg.temperature, -1).cpu()
            nxt = torch.stack([torch.multinomial(probs[b], 1, generator=gens[b]) for b in range(B)]).to(dev)
        else:
            nxt = logits.argmax(-1, keepdim=True)
        done |= torch.isin(nxt[:, 0].cpu(), torch.tensor(cfg.eos_ids))
        start += n_in
        cur = torch.cat([cur, nxt], 1)
        inp = nxt
        if cfg.stop_at_eos and bool(done.all()):
            break
    return {"tokens": cur[:, P:].cpu(), "finished": done}


@torch.no_grad()
def teacher_forced(model, hooks: SteerHooks, tokens: Tensor, alphas: Tensor, source: Source | None, *,
                   min_pos: int = 32, max_pos: int = 255, recorder: Recorder | None = None) -> dict:
    """One forward of fixed rows ``tokens [B, t]`` with writes at every position in ``[min_pos, max_pos]`` (no
    generation): the teacher-forced counterpart (fitting amortized directions, scoring texts)."""
    dev = next(model.parameters()).device
    tokens = tokens.to(dev)
    positions = torch.arange(tokens.shape[1], device=dev)
    cols = ((positions >= min_pos) & (positions <= max_pos)).nonzero().squeeze(-1)
    writes, wmode = None, "add"
    if source is not None and cols.numel():
        ctx = StepCtx(tokens=tokens, pos=positions[cols], alphas=alphas.to(dev), step=0)
        if source.needs_live:
            ctx.live = _probe(model, hooks, cols, tokens, None, 0, None)
            pw = getattr(source, "probe_writes", None)
            if pw is not None:
                ctx.live_steered = _probe(model, hooks, cols, tokens, None, 0, pw(ctx))
        writes, wmode = source.writes(ctx), source.mode
    hooks.arm(cols, writes=writes, wmode=wmode, record=True)
    h = _inner(model)(input_ids=tokens, use_cache=False).last_hidden_state
    st = hooks.disarm()
    if recorder is not None:
        recorder.add(0, positions[cols], tokens, st, hooks)
    return {"logits": readout(model.lm_head, h).float(), "st": st, "cols": cols}
