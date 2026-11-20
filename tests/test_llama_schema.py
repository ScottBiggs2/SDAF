"""Llama-3.2-1B trace schema: hooks, packing, residual identities (random weights, no download).

Runs only under ``SPECDEC_FAMILY=llama32_1b`` (the family is fixed at import time; see
models/family.py), e.g. ``SPECDEC_FAMILY=llama32_1b pytest tests/test_llama_schema.py``.
Uses the real Llama-3.2-1B widths with 2 layers (the schema is per-block, so ``n_layers=2``
exercises every slot, both boundary blocks included).
"""
from __future__ import annotations

import pytest
import torch

from specdec_af.models.family import SPEC

pytestmark = pytest.mark.skipif(SPEC.name != "llama32_1b", reason="needs SPECDEC_FAMILY=llama32_1b")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from specdec_af.models.chunk_index import (  # noqa: E402
    D_CHUNK, N_LAYERS_DEFAULT, SLOT_OFFSETS, TERMINAL_BLOCK, pack_chunks, unpack_slot,
)
from specdec_af.models.hooks import expected_hook_keys, gather_hook_positions, register_hooks  # noqa: E402

L = 2


@pytest.fixture(scope="module")
def model():
    cfg = LlamaConfig(
        vocab_size=1000, hidden_size=2048, intermediate_size=8192, num_hidden_layers=L,
        num_attention_heads=32, num_key_value_heads=8, head_dim=64, tie_word_embeddings=True,
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval()


def test_constants():
    assert (D_CHUNK, N_LAYERS_DEFAULT, TERMINAL_BLOCK) == (31744, 16, 15)
    assert SLOT_OFFSETS["qkv_out"][1] - SLOT_OFFSETS["qkv_out"][0] == 3072


def test_hooks_pack_and_identities(model):
    ids = torch.randint(0, 1000, (2, 12))
    handles, buf = register_hooks(model)
    with torch.no_grad():
        out = model(ids)
    for h in handles:
        h.remove()
    keys = set(buf)
    assert keys == set(expected_hook_keys(L))
    # terminal identity: lm_head(ln_f_out) == logits
    torch.testing.assert_close(model.lm_head(buf["ln_f_out"]), out.logits, atol=1e-4, rtol=1e-4)
    # residual stream: embed + sum(o_proj + down) == pre-final-norm residual
    resid = buf["embed_out"].clone()
    for l in range(L):
        resid = resid + buf[f"attn_proj_out_l{l}"] + buf[f"mlp_proj_out_l{l}"]
    torch.testing.assert_close(model.model.norm(resid), buf["ln_f_out"], atol=1e-4, rtol=1e-4)
    # packing
    pos = torch.tensor([[3, 7], [5, 11]])
    chunks = pack_chunks(gather_hook_positions(buf, pos), n_layers=L)
    assert chunks.shape == (2, 2, L, D_CHUNK)
    qkv = unpack_slot(chunks, 1, "qkv_out")
    g = lambda k: gather_hook_positions({k: buf[k]}, pos)[k]  # noqa: E731
    torch.testing.assert_close(qkv, torch.cat([g("q_out_l1"), g("k_out_l1"), g("v_out_l1")], -1))
    assert unpack_slot(chunks, 1, "boundary_in").abs().sum() == 0  # zero-padded off block 0
    assert unpack_slot(chunks, 0, "boundary_out").abs().sum() == 0  # (n_layers=L: terminal is L-1=1)
    torch.testing.assert_close(unpack_slot(chunks, L - 1, "boundary_out"), g("ln_f_out"))
