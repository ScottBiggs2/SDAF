"""The frozen LM at one position per row: records, residual stream, and residual / MLP-write edits (push 2).

Push 2 scores every latent-space edit by what the target LM does with it. The edit point is the residual
stream r_b **entering block b** at the row's last position p (``pos``). Because p is the last token, the
next-token logits depend on earlier positions only through their K/V, and those are untouched. So
replacing r_b(p) by the true counterfactual's r_b(p′) reproduces the counterfactual logits **exactly**
(``tests/test_concepts_llama.py``).

* :meth:`LMTap.records`: per-block chunks ``[B, n_blocks, D_CHUNK]`` at ``pos`` (the trace the VAE encodes).
* :meth:`LMTap.run`: one forward; returns the logits at ``pos`` and the residual stream ``[B, n_blocks + 1, d]``
  (r_0 = embedding … r_L = last block output, before the final norm). Optional edits:
  ``resid={b: r [B, d]}`` replaces r_b(p); ``resid_add={b: δ [B, d]}`` adds to it; ``mlp={b: fn(m) -> m′}``
  rewrites block b's MLP output (down_proj) at p, which is where SAE steering acts.
* :func:`resid_from_record`: r_b rebuilt from a (decoded) record: boundary_in + Σ_{l<b} (a_l + m_l).

Family-agnostic (GPT-2 and Llama module layouts, via ``analysis/substitution.py``). The LM must be fp32.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from specdec_af.analysis.substitution import _block_modules, _blocks, _final_norm, _inner
from specdec_af.data.collect_v2 import gather_chunks
from specdec_af.models.chunk_index import SLOT_OFFSETS
from specdec_af.models.hooks import register_hooks


def slot(rec: Tensor, name: str) -> Tensor:
    """``rec [..., D_CHUNK]`` → that slot's columns."""
    s, e = SLOT_OFFSETS[name]
    return rec[..., s:e]


def resid_from_record(rec: Tensor, b: int) -> Tensor:
    """r_b (the residual entering block b) from a record ``[B, n_blocks, D_CHUNK]``: boundary_in(block 0) +
    Σ_{l<b} (attn_proj_out_l + mlp_proj_out_l). ``b = n_blocks`` gives the last block's output."""
    r = slot(rec[:, 0], "boundary_in").float()
    for l in range(b):
        r = r + slot(rec[:, l], "attn_proj_out").float() + slot(rec[:, l], "mlp_proj_out").float()
    return r


class LMTap:
    """Hooks on a frozen fp32 causal LM. Use :meth:`records` and :meth:`run`; :meth:`close` removes the hooks."""

    def __init__(self, model) -> None:
        if next(model.parameters()).dtype != torch.float32:
            raise ValueError("LMTap needs the fp32 teacher (edits are written in the model's dtype)")
        self.model = model
        self.blocks = _blocks(model)
        self.L = len(self.blocks)
        self.norm = _final_norm(model)
        self.gather = {"positions": None}
        self.handles, self.buf = register_hooks(model, gather=self.gather)
        self.st: dict | None = None
        for l, blk in enumerate(self.blocks):
            self.handles.append(blk.register_forward_pre_hook(self._pre(l), with_kwargs=True))
        self.handles.append(self.blocks[-1].register_forward_hook(self._post_last))
        for l in range(self.L):
            self.handles.append(_block_modules(model, l)["mlp_proj_out"].register_forward_hook(self._mlp(l)))

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    # -- hooks ---------------------------------------------------------------------------------------------
    def _pre(self, l: int):
        def hook(_m, args, kwargs):
            st = self.st
            if st is None:
                return None
            hs = args[0] if args else kwargs["hidden_states"]
            ar, p = st["ar"], st["pos"]
            new = None
            if l in st["resid"] or l in st["resid_add"]:
                new = hs.clone()
                if l in st["resid"]:
                    new[ar, p] = st["resid"][l].to(hs.dtype)
                if l in st["resid_add"]:
                    new[ar, p] = new[ar, p] + st["resid_add"][l].to(hs.dtype)
                hs = new
            st["r"][:, l] = hs[ar, p].float()
            if new is None:
                return None
            if args:
                return (new, *args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = new
            return args, kwargs
        return hook

    def _post_last(self, _m, _i, out):
        st = self.st
        if st is not None:
            hs = out[0] if isinstance(out, tuple) else out
            st["r"][:, self.L] = hs[st["ar"], st["pos"]].float()
        return None

    def _mlp(self, l: int):
        def hook(_m, _i, out):
            st = self.st
            if st is None or l not in st["mlp"]:
                return None
            ar, p = st["ar"], st["pos"]
            out = out.clone()
            out[ar, p] = st["mlp"][l](out[ar, p].float()).to(out.dtype)
            return out
        return hook

    # -- API -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def records(self, ids: Tensor, pos: Tensor) -> Tensor:
        """Per-block chunks at ``pos [B]`` → ``[B, n_blocks, D_CHUNK]`` fp32. ``ids`` may be longer than pos + 1
        (the model is causal); it is cut at max(pos) + 1."""
        ids = ids[:, :int(pos.max()) + 1]
        return gather_chunks(self.model, self.buf, ids, pos.view(-1, 1), gather=self.gather).float()

    @torch.no_grad()
    def run(self, ids: Tensor, pos: Tensor, *, resid: dict[int, Tensor] | None = None,
            resid_add: dict[int, Tensor] | None = None,
            mlp: dict[int, Callable[[Tensor], Tensor]] | None = None) -> tuple[Tensor, Tensor]:
        """One forward with optional edits at ``pos``. Returns ``(logits [B, V] fp32, r [B, n_blocks + 1, d])``."""
        ids = ids[:, :int(pos.max()) + 1]
        B = ids.shape[0]
        d = int(getattr(self.model.config, "hidden_size", None) or self.model.config.n_embd)
        ar = torch.arange(B, device=ids.device)
        self.st = {"ar": ar, "pos": pos.to(ids.device), "resid": resid or {}, "resid_add": resid_add or {},
                   "mlp": mlp or {}, "r": torch.zeros(B, self.L + 1, d, device=ids.device)}
        self.gather["positions"] = self.st["pos"].view(-1, 1)   # record hooks keep only p (memory)
        try:
            h = _inner(self.model)(input_ids=ids).last_hidden_state     # final norm applied
            logits = self.model.lm_head(h[ar, self.st["pos"]]).float()
            r = self.st["r"]
        finally:
            self.st = None
            self.gather["positions"] = None
        return logits, r


def kl_rows(p_logits: Tensor, q_logits: Tensor) -> Tensor:
    """KL(P‖Q) per row from logits (fp64)."""
    lp, lq = p_logits.double().log_softmax(-1), q_logits.double().log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)
