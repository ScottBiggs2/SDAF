"""Massive-activation audit + bf16-vs-fp32 teacher parity for the frozen LM (Phase-0c gate).

Given a handful of token windows (a ``train.npy`` / ``val.npy`` token array, or random tokens for a
smoke), forward the teacher once with every trace hook recording full ``[B, T, D]`` outputs and report

  * ``max|x|`` and rms per **slot** and per **block** (hooks mapped to the family's slots; q/k/v share ``qkv_out``),
    split into BOS positions vs the other positions (massive activations sit on BOS / early tokens),
  * the global max and an **fp16 overflow flag** (max|x| > 65504: fp16 trace storage is unsafe),
  * a bf16-vs-fp32 teacher parity check: top-1 agreement of the bf16 teacher with the fp32 one at the
    sampled-position range ``[p_min, T)`` excluding BOS (gate: >= 0.99, as in S2), plus max |dlogit|.

Run on a GPU node (``SPECDEC_FAMILY=llama32_1b``)::

    python scripts/aicr/audit_activations.py --model meta-llama/Llama-3.2-1B-Instruct \\
        --tokens $TOK/l1b/val.npy --n-windows 64 --out $OUT/audit.json

``audit(model_fp32, windows, bos_id)`` / ``parity(...)`` are importable (tests use a tiny random Llama).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from specdec_af.models.family import SPEC  # noqa: E402
from specdec_af.models.hooks import expected_hook_keys, register_hooks  # noqa: E402
from specdec_af.models.chunk_index import SLOT_NAMES  # noqa: E402

FP16_MAX = 65504.0


def _hook_slot(key: str) -> tuple[str, int | None]:
    """``'q_out_l3' -> ('qkv_out', 3)``; ``embed_out -> ('boundary_in', None)``; ``ln_f_out -> ('boundary_out', None)``."""
    if key == "embed_out":
        return "boundary_in", None
    if key == "ln_f_out":
        return "boundary_out", None
    name, l = key.rsplit("_l", 1)
    for slot in SLOT_NAMES:
        if name in SPEC.sources(slot):
            return slot, int(l)
    raise KeyError(key)


@torch.no_grad()
def audit(model, windows: torch.Tensor, bos_id: int | None, *, micro_bs: int = 4) -> dict:
    """Stats of every hook output over ``windows [N, T]`` (positions split BOS / non-BOS)."""
    device = next(model.parameters()).device
    handles, buf = register_hooks(model)
    acc: dict[tuple[str, int | None], dict] = {}
    try:
        for s in range(0, windows.shape[0], micro_bs):
            ids = windows[s:s + micro_bs].to(device)
            model(input_ids=ids)
            is_bos = (ids == bos_id) if bos_id is not None else torch.zeros_like(ids, dtype=torch.bool)
            for key in expected_hook_keys(len(buf_layers(model))):
                x = buf[key].float()
                slot_l = _hook_slot(key)
                a = acc.setdefault(slot_l, {"max_bos": 0.0, "max_other": 0.0, "ss": 0.0, "n": 0})
                ax = x.abs()
                a["max_bos"] = max(a["max_bos"], float(ax[is_bos].max()) if is_bos.any() else 0.0)
                a["max_other"] = max(a["max_other"], float(ax[~is_bos].max()) if (~is_bos).any() else 0.0)
                a["ss"] += float((x[~is_bos] ** 2).sum())
                a["n"] += int(x[~is_bos].numel())
    finally:
        for h in handles:
            h.remove()
    per_slot: dict[str, dict] = {}
    for (slot, l), a in sorted(acc.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
        e = per_slot.setdefault(slot, {"blocks": {}, "max_abs": 0.0})
        e["blocks"][str(0 if l is None and slot == "boundary_in" else (len(buf_layers(model)) - 1 if l is None else l))] = {
            "max_abs_bos": a["max_bos"], "max_abs_other": a["max_other"],
            "rms_other": (a["ss"] / max(a["n"], 1)) ** 0.5,
        }
        e["max_abs"] = max(e["max_abs"], a["max_bos"], a["max_other"])
    gmax = max(e["max_abs"] for e in per_slot.values())
    per_block: dict[str, float] = {}
    for e in per_slot.values():
        for b, v in e["blocks"].items():
            per_block[b] = max(per_block.get(b, 0.0), v["max_abs_bos"], v["max_abs_other"])
    return {"n_windows": int(windows.shape[0]), "seq_len": int(windows.shape[1]), "global_max_abs": gmax,
            "fp16_overflow": bool(gmax > FP16_MAX), "per_slot": per_slot, "per_block_max_abs": per_block}


def buf_layers(model):
    inner = getattr(model, "transformer", None)
    return inner.h if inner is not None else model.model.layers


@torch.no_grad()
def parity(model_fp32, windows: torch.Tensor, bos_id: int | None, *, p_min: int = 32, micro_bs: int = 4) -> dict:
    """bf16 copy of ``model_fp32`` vs the fp32 teacher: top-1 agreement over positions ``[p_min, T)`` (non-BOS)."""
    m16 = copy.deepcopy(model_fp32).to(torch.bfloat16)
    dev = next(model_fp32.parameters()).device
    agree = tot = 0
    max_dl = 0.0
    for s in range(0, windows.shape[0], micro_bs):
        ids = windows[s:s + micro_bs].to(dev)
        l32 = model_fp32(input_ids=ids).logits[:, p_min:].float()
        l16 = m16(input_ids=ids).logits[:, p_min:].float()
        keep = (ids[:, p_min:] != bos_id) if bos_id is not None else torch.ones_like(ids[:, p_min:], dtype=torch.bool)
        agree += int(((l32.argmax(-1) == l16.argmax(-1)) & keep).sum())
        tot += int(keep.sum())
        max_dl = max(max_dl, float((l32 - l16)[keep].abs().max()))
    return {"top1_agreement": agree / max(tot, 1), "n_positions": tot, "max_abs_logit_diff": max_dl,
            "gate_ok": agree / max(tot, 1) >= 0.99}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default=None, help="HF repo / path (default: the family's)")
    p.add_argument("--tokens", default=None, help="token .npy with a *_meta.json (default: random tokens)")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--n-windows", type=int, default=32)
    p.add_argument("--p-min", type=int, default=32)
    p.add_argument("--micro-bs", type=int, default=4)
    p.add_argument("--out", default=None)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    from specdec_af.data.stream import TokenSequences, load_frozen
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = load_frozen(args.model or SPEC.hf_name, device, "fp32")  # fp32 reference; parity makes the bf16 copy
    bos_id = None
    if args.tokens:
        seqs = TokenSequences(args.tokens, args.seq_len)
        bos_id = seqs.bos_id
        ids = np.linspace(0, len(seqs) - 1, args.n_windows).astype(np.int64)  # spread over the array
        windows = torch.from_numpy(seqs.seqs(ids))
    else:
        g = torch.Generator().manual_seed(0)
        windows = torch.randint(10, SPEC.vocab_size, (args.n_windows, args.seq_len), generator=g)
    rep = {"family": SPEC.name, "model": args.model or SPEC.hf_name, "bos_id": bos_id,
           "audit_fp32": audit(model, windows, bos_id, micro_bs=args.micro_bs),
           "parity_bf16_vs_fp32": parity(model, windows, bos_id, p_min=args.p_min, micro_bs=args.micro_bs)}
    a, pa = rep["audit_fp32"], rep["parity_bf16_vs_fp32"]
    print(f"global max|x| = {a['global_max_abs']:.4g}  fp16_overflow={a['fp16_overflow']}")
    for slot, e in a["per_slot"].items():
        print(f"  {slot:14s} max|x| {e['max_abs']:.4g}")
    print(f"bf16 vs fp32 top-1 agreement {pa['top1_agreement']:.4f} on {pa['n_positions']} positions "
          f"(max |dlogit| {pa['max_abs_logit_diff']:.3g})  gate_ok={pa['gate_ok']}")
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
