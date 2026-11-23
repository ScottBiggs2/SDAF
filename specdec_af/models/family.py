"""Model-family spec: the one place that says what the traced network looks like.

The trace schema (slots, widths, block count, terminal block) is a property of the
traced LM. The codebase imports it as module constants from
:mod:`specdec_af.models.chunk_index` (``D_CHUNK``, ``SLOT_OFFSETS``, ``N_LAYERS_DEFAULT``,
``TERMINAL_BLOCK`` ...), so the family is resolved **once, at import time**, from the
``SPECDEC_FAMILY`` environment variable (default ``gpt2``: every GPT-2 code path and test is
unchanged). Launch scripts export ``SPECDEC_FAMILY=llama32_1b``; ``assert_family`` guards the
config against a mismatch. One process = one family (tests for the other family use a subprocess).

Slots vs hooks: a *hook* is one module output (``q_out``); a *slot* is a contiguous region of
the chunk (``qkv_out`` = q ‖ k ‖ v). ``slot_sources`` maps a slot to the hooks that fill it, in order.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

ENV_VAR = "SPECDEC_FAMILY"


@dataclass(frozen=True)
class FamilySpec:
    name: str
    hf_name: str                       # default HF repo id of the frozen model
    n_layers: int
    d_model: int
    vocab_size: int
    slot_widths: tuple[tuple[str, int], ...]      # ordered chunk layout, incl. boundary_in / boundary_out
    hook_names: tuple[str, ...]                   # per-block module-output hooks, canonical order
    slot_sources: dict[str, tuple[str, ...]] = field(default_factory=dict)  # slot -> hooks (identity if absent)
    mask_note: str = ""

    @property
    def slot_names(self) -> tuple[str, ...]:
        return tuple(n for n, _ in self.slot_widths)

    @property
    def d_chunk(self) -> int:
        return sum(w for _, w in self.slot_widths)

    def sources(self, slot: str) -> tuple[str, ...]:
        return self.slot_sources.get(slot, (slot,))


GPT2 = FamilySpec(
    name="gpt2",
    hf_name="openai-community/gpt2",
    n_layers=12,
    d_model=768,
    vocab_size=50257,
    slot_widths=(
        ("boundary_in", 768), ("ln_1_out", 768), ("c_attn_out", 2304), ("attn_proj_out", 768),
        ("ln_2_out", 768), ("c_fc_out", 3072), ("mlp_proj_out", 768), ("boundary_out", 768),
    ),
    hook_names=("ln_1_out", "c_attn_out", "attn_proj_out", "ln_2_out", "c_fc_out", "mlp_proj_out"),
)

# Llama-3.2-1B: 16 layers, d 2048, 32 heads / 8 KV heads (head_dim 64 -> q 2048, k 512, v 512),
# MLP 8192 SwiGLU (gate, up -> silu(gate)*up -> down), RMSNorm, RoPE, tied 128,256-token embeddings.
# Slots keep the GPT-2 names where the role is identical (ln_1_out = input_layernorm, attn_proj_out =
# o_proj, ln_2_out = post_attention_layernorm, mlp_proj_out = down_proj). q/k/v are separate module
# outputs (pre-RoPE) packed into one qkv slot; gate and up are separate slots (the product silu(gate)*up
# is not a theta@x output and is not stored). D_CHUNK = 31,744.
LLAMA32_1B = FamilySpec(
    name="llama32_1b",
    hf_name="meta-llama/Llama-3.2-1B-Instruct",
    n_layers=16,
    d_model=2048,
    vocab_size=128256,
    slot_widths=(
        ("boundary_in", 2048), ("ln_1_out", 2048), ("qkv_out", 3072), ("attn_proj_out", 2048),
        ("ln_2_out", 2048), ("gate_out", 8192), ("up_out", 8192), ("mlp_proj_out", 2048),
        ("boundary_out", 2048),
    ),
    hook_names=("ln_1_out", "q_out", "k_out", "v_out", "attn_proj_out", "ln_2_out", "gate_out", "up_out",
                "mlp_proj_out"),
    slot_sources={"qkv_out": ("q_out", "k_out", "v_out")},
)

FAMILIES: dict[str, FamilySpec] = {GPT2.name: GPT2, LLAMA32_1B.name: LLAMA32_1B}


def active_family() -> FamilySpec:
    name = os.environ.get(ENV_VAR, "gpt2")
    if name not in FAMILIES:
        raise ValueError(f"{ENV_VAR}={name!r}; valid: {sorted(FAMILIES)}")
    return FAMILIES[name]


SPEC: FamilySpec = active_family()


def assert_family(cfg_family: str | None) -> None:
    """Fail loudly if a config names a family other than the one this process imported."""
    want = cfg_family or "gpt2"
    if want != SPEC.name:
        raise RuntimeError(
            f"config model.family={want!r} but this process runs {SPEC.name!r}; "
            f"export {ENV_VAR}={want} before starting python"
        )
