"""Load the system under test once (DiT + its VAE + the frozen LM) and the shared cell vocabulary.

Every concept script takes ``--ldm-checkpoint``; the VAE is the one the DiT checkpoint names
(``cfg.vae_checkpoint``) unless overridden. The LM follows ``SPECDEC_FAMILY``: GPT-2 small (push 1) or
Llama-3.2-1B-Instruct (push 2); fp32, eval mode, frozen, eager attention.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from specdec_af.concepts.velocity import LiveCoords
from specdec_af.models.family import SPEC

if SPEC.name == "llama32_1b":   # AICR working set (llama1b_artifact_ledger.md); $SDAF_OUT / $SDAF_ROOT from aicr_env.sh
    DEFAULT_LDM = "${SDAF_OUT}/ldm/dit_B_plain/saved/step_00060476_resume.pt"
    DEFAULT_TOKENS = "${SDAF_ROOT}/tokens/l1b"
    DEFAULT_OUT = "${SDAF_OUT}/concepts"
else:
    DEFAULT_LDM = "${SCRATCH}/specdec_af/outputs/ldm/S2-ldm256-B-flow/checkpoints/final.pt"
    DEFAULT_TOKENS = "${SCRATCH}/specdec_af/tokens/s1"
    DEFAULT_OUT = "${SCRATCH}/specdec_af/outputs/concepts"

WEEKDAYS = [" Monday", " Tuesday", " Wednesday", " Thursday", " Friday", " Saturday", " Sunday"]
MONTHS = [" January", " February", " March", " April", " May", " June", " July", " August", " September",
          " October", " November", " December"]
CONTROLS = [" the", ",", ".", " of", " and", " to", " in", " is", " that", " for"]   # frequent: E1 / E2 / E3
OTHERS = [" one", " two", " three", " four", " five", " king", " queen", " man", " woman", " he", " she",
          " dog", " house", " said"]
CELL_WORDS = WEEKDAYS + MONTHS + CONTROLS + OTHERS
# push 2 (Llama): counterfactual swap families (X1) and polysemous tokens (D2); single tokens checked at export
SWAP_FAMILIES = {"weekday": WEEKDAYS, "month": MONTHS, "pronoun": [" he", " she"],
                 "number": [" one", " two", " three", " four", " five"]}
POLYSEMOUS = [" bank", " bat", " spring", " match", " light", " right", " play", " fair", " ring", " watch"]


def expand(p: str | os.PathLike) -> Path:
    return Path(os.path.expandvars(str(p))).expanduser()


def load_lm(device):
    """The family's frozen fp32 LM (eager attention, no grads)."""
    if SPEC.name == "llama32_1b":
        from specdec_af.data.stream import load_frozen_llama
        m = load_frozen_llama(SPEC.hf_name, device=device, dtype=torch.float32)
        m.set_attn_implementation("eager")
        return m
    from transformers import GPT2LMHeadModel
    g = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").to(device).eval()
    for p in g.parameters():
        p.requires_grad_(False)
    return g


def load_system(ldm_checkpoint: str, *, vae_checkpoint: str | None = None, device="cuda",
                with_gpt2: bool = True, with_lm: bool | None = None) -> dict:
    """``{ldm, ema, vae, chunk_norm, lm, gpt2, live, ldm_step, vae_checkpoint, config}``. ``lm`` is the family's
    frozen LM (``with_lm``, default ``with_gpt2``); ``gpt2`` is the same object on the GPT-2 family, else None."""
    from specdec_af.ldm.train_ldm import load_ldm_checkpoint
    from specdec_af.training.checkpoint import load_vae_checkpoint

    ck = load_ldm_checkpoint(expand(ldm_checkpoint), device=device)
    vpath = expand(vae_checkpoint or ck["config"].vae_checkpoint)
    vae = load_vae_checkpoint(vpath, device=device)
    out = {"ldm": ck["ldm"], "ema": ck["ema"], "vae": vae["vae"].eval(), "chunk_norm": vae["chunk_norm"].to(device),
           "live": LiveCoords(ck["ldm"].latents.keep.cpu()), "ldm_step": ck["step"], "vae_checkpoint": str(vpath),
           "config": ck["config"], "gpt2": None, "lm": None}
    if with_gpt2 if with_lm is None else with_lm:
        out["lm"] = load_lm(device)
        if SPEC.name == "gpt2":
            out["gpt2"] = out["lm"]
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def provenance(sys: dict, **kw) -> dict:
    """The reporting fields every output records (brief §13 reporting rules)."""
    return {"family": SPEC.name, "ldm_step": sys["ldm_step"], "vae_checkpoint": sys["vae_checkpoint"],
            "weights": "ema", "d_live": sys["live"].d_live, "single_seed": True, **kw}
