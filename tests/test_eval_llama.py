"""Eval suite on Llama-3.2-1B-shaped random models (no download): consistency identities, substitution hooks,
the GLP-style comparison (E6), benchmark query building.

Runs only under ``SPECDEC_FAMILY=llama32_1b`` (the family is fixed at import time; see models/family.py):
``SPECDEC_FAMILY=llama32_1b pytest tests/test_eval_llama.py``. Uses the real widths with 2 layers
(the schema is per block; ``n_layers=2`` exercises every slot and both boundary blocks), vocab 1000.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from specdec_af.models.family import SPEC

pytestmark = pytest.mark.skipif(SPEC.name != "llama32_1b", reason="needs SPECDEC_FAMILY=llama32_1b")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from specdec_af.analysis import glp_compare as glp  # noqa: E402
from specdec_af.analysis.consistency import (  # noqa: E402
    INTRA_IDENTITIES, LlamaWeights, load_consistency_weights, summarize_consistency, trace_consistency,
)
from specdec_af.analysis.substitution import SubstitutionHooks, all_conditions, open_loop, parse_condition  # noqa: E402
from specdec_af.ldm.metrics import residual_stream  # noqa: E402
from specdec_af.models.chunk_index import D_CHUNK, SLOT_OFFSETS, pack_chunks  # noqa: E402
from specdec_af.models.chunk_norm import ChunkNorm  # noqa: E402
from specdec_af.models.hooks import gather_hook_positions, register_hooks  # noqa: E402

L, V = 2, 1000


@pytest.fixture(scope="module")
def model():
    cfg = LlamaConfig(vocab_size=V, hidden_size=2048, intermediate_size=8192, num_hidden_layers=L,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=64, tie_word_embeddings=True,
                      max_position_embeddings=512)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def traces(model):
    torch.manual_seed(1)
    ids = torch.randint(1, V, (3, 24))
    pos = torch.tensor([[0, 11, 23], [5, 6, 20], [1, 2, 3]])
    handles, buf = register_hooks(model)
    with torch.no_grad():
        model(ids)
    for h in handles:
        h.remove()
    return pack_chunks(gather_hook_positions(buf, pos), n_layers=L).reshape(-1, L, D_CHUNK)


# -- consistency ----------------------------------------------------------------------------------

def test_llama_identities_hold_on_a_real_forward(model, traces):
    w = load_consistency_weights(model)
    assert isinstance(w, LlamaWeights)
    errs = trace_consistency(traces, w, n_layers=L)
    assert len(errs) == L * 6 + 1 and {k.rsplit("_b", 1)[0] for k in errs if "_b" in k} == {*INTRA_IDENTITIES, "ln_1", "ln_2"}
    worst = {k: float(v.max()) for k, v in errs.items()}
    assert max(worst.values()) < 1e-4, sorted(worst.items(), key=lambda kv: -kv[1])[:5]
    s = summarize_consistency(errs, n_layers=L)
    assert s["n_items"] == 9 and s["cross_median"] < 1e-4 and len(s["per_block"]["gate"]["median"]) == L


@pytest.mark.parametrize("slot,key", [("qkv_out", "qkv_b1"), ("gate_out", "gate_b1"), ("up_out", "up_b1"),
                                      ("mlp_proj_out", "down_b1"), ("ln_1_out", "ln_1_b1"), ("ln_2_out", "ln_2_b1")])
def test_llama_corruption_is_detected(model, traces, slot, key):
    bad = traces.clone()
    s, e = SLOT_OFFSETS[slot]
    bad[:, 1, s:e] += 0.5 * bad[:, 1, s:e].std() * torch.randn_like(bad[:, 1, s:e])
    assert float(trace_consistency(bad, load_consistency_weights(model), n_layers=L)[key].min()) > 1e-2


def test_llama_residual_chain_detects_attn_proj_corruption(model, traces):
    bad = traces.clone()
    s, e = SLOT_OFFSETS["attn_proj_out"]
    bad[:, 0, s:e] += 5.0 * torch.randn_like(bad[:, 0, s:e])
    errs = trace_consistency(bad, load_consistency_weights(model), n_layers=L)
    assert float(errs["ln_2_b0"].min()) > 1e-2 and float(errs["ln_1_b1"].min()) > 1e-2
    assert float(errs["qkv_b0"].max()) < 1e-4  # same-block intra identities are unaffected


# -- stub VAEs ------------------------------------------------------------------------------------

class IdentityVAE(nn.Module):
    """mu = x, decode(z) = z: a perfect 'VAE' (d_latent = D_CHUNK) to validate the plumbing end to end."""
    d_latent = D_CHUNK

    def encode(self, x):
        return x, torch.full_like(x, -10.0)

    def decode(self, z, bid):
        return z


class LinearVAE(nn.Module):
    """Random linear bottleneck: reconstructions are garbage (FVU ~ 1), but everything must stay finite."""

    def __init__(self, d=32):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.d_latent = d
        self.E = nn.Parameter(torch.randn(D_CHUNK, d, generator=g) / D_CHUNK ** 0.5, requires_grad=False)
        self.Dm = nn.Parameter(torch.randn(d, D_CHUNK, generator=g) / d ** 0.5, requires_grad=False)

    def encode(self, x):
        mu = x @ self.E
        return mu, torch.zeros_like(mu)

    def decode(self, z, bid):
        return z @ self.Dm


# -- substitution hooks ---------------------------------------------------------------------------

def test_llama_substitution_hooks(model):
    cn = ChunkNorm(n_layers=L)
    torch.manual_seed(2)
    toks, pos = torch.randint(1, V, (3, 20)), torch.tensor([5, 12, 19])
    h = SubstitutionHooks(model, IdentityVAE(), cn, "option_d", seed=0)
    try:
        assert h.n_layers == L
        clean = {k: v.clone() for k, v in h.run(toks, pos, mode="passthrough", active=set()).items()}
        ref = model(input_ids=toks).logits[torch.arange(3), pos]
        torch.testing.assert_close(clean["logits"], ref.float(), atol=1e-4, rtol=1e-4)
        assert clean["resid"].shape == (3, L + 1, 2048) and clean["chunks"].shape == (3, L, D_CHUNK)
        # the live chunk's residual identity: resid[l+1] = resid[l] + attn + mlp
        s_a, e_a = SLOT_OFFSETS["attn_proj_out"]
        s_m, e_m = SLOT_OFFSETS["mlp_proj_out"]
        c0 = clean["chunks"][:, 0]
        torch.testing.assert_close(clean["resid"][:, 1], clean["resid"][:, 0] + c0[:, s_a:e_a] + c0[:, s_m:e_m], atol=1e-4, rtol=1e-4)
        for cond in ("identity_0", "identity_1", "stack_identity", "vae_0", "stack_closed"):  # IdentityVAE: vae == identity
            mode, active = parse_condition(cond, L)
            out = h.run(toks, pos, mode=mode, active=active)
            torch.testing.assert_close(out["logits"], clean["logits"], atol=1e-3, rtol=1e-3)
        op = open_loop(h, clean["chunks"])  # decoded trace alone: residual rebuilt from slots; terminal = block L-1
        torch.testing.assert_close(op["resid"][:, L], clean["resid"][:, L], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(op["logits"], clean["logits"], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(op["terminal_logits"], clean["logits"], atol=1e-3, rtol=1e-3)
        # a lossy VAE moves the logits, and earlier positions stay untouched (isolation)
        h.vae = LinearVAE()
        out = h.run(toks, pos, mode="vae", active={0})
        assert (out["logits"] - clean["logits"]).abs().max() > 1e-3
    finally:
        h.remove()
    assert len(all_conditions(L)) == 1 + 4 * L + 3


# -- GLP-style comparison -------------------------------------------------------------------------

def _cfg(**kw):
    base = dict(layer=0, n_fd=8, positions_per_seq=4, p_min=2, batch=2, splice_seqs=4, splice_batch=2, late_from=4,
                n_per_position=4, n_latent=8, fd_batch=4, micro_batch=64, seed=0)
    base.update(kw)
    return glp.GLPConfig(**base)


def test_glp_identity_vae_is_a_perfect_reconstruction(model, tmp_path):
    torch.manual_seed(5)
    seqs = torch.randint(1, V, (6, 16))
    splice = torch.randint(1, V, (2, 16))
    cn = ChunkNorm(n_layers=L)
    res = glp.run_glp_compare(model, IdentityVAE(), cn, "option_d", seqs, cfg=_cfg(layer=1, compute_latent=False), splice_seqs=splice, device="cpu",
                              out_dir=tmp_path, verbose=False)
    assert res["resid_identity_max_rel_err"] < 1e-4  # chunk-derived residual == layer output (pack/unpack)
    r = res["recon"]["resid"]
    assert r["fvu"] < 1e-8 and r["cosine"] > 1 - 1e-6 and r["nmse"] < 1e-8
    sp = res["splice"]
    assert abs(sp["all"]["dce"]["identity"]) < 1e-3 and abs(sp["all"]["dce"]["vae"]) < 1e-3
    assert abs(sp["all"]["dce"]["zero"]) > 1e-3  # ablation moves the loss (random weights: sign arbitrary)
    assert res["fd"]["vae_recon_vs_own_real"] < 1e-6
    assert all(m["dce"] < 1e-3 for k, m in res["per_position"].items() if k != "clean")
    assert (tmp_path / "glp_compare.json").exists() and "Caveats" in (tmp_path / "summary.txt").read_text()
    assert (tmp_path / "resid_stats.pt").exists()


def test_glp_random_vae_is_finite_and_bad(model, tmp_path):
    torch.manual_seed(6)
    seqs, splice = torch.randint(1, V, (6, 16)), torch.randint(1, V, (2, 16))
    calls = []

    def dit_fn(kind, tokens, pos, bi):  # stub sampler: random chunks (blocks 0..layer)
        calls.append(kind)
        return torch.randn(tokens.shape[0], 1, D_CHUNK)

    res = glp.run_glp_compare(model, LinearVAE(), ChunkNorm(n_layers=L), "option_d", seqs, cfg=_cfg(layer=0),
                              splice_seqs=splice, dit_fn=dit_fn, device="cpu", verbose=False)
    assert {"unconditional", "conditioned"} == set(calls)
    assert res["recon"]["resid"]["fvu"] > 0.5
    for k in ("real_vs_real", "vae_recon", "dit_unconditional", "dit_conditioned"):
        assert np.isfinite(res["fd"][k])
    tr = res["recon"]["trace"]
    assert tr["fvu"][0][0] is not None and tr["fvu"][0][8] is None  # boundary_in live only at block 0 ...
    assert tr["fvu"][1][0] is None and tr["fvu"][1][8] is not None  # ... boundary_out only at the terminal block
    assert res["latent"]["n_blocks"] == L and res["fd"]["n"] == 8


def test_llama_block_chunk_matches_pack_chunks(model):
    ids = torch.randint(1, V, (2, 10))
    handles, buf = register_hooks(model)
    with torch.no_grad():
        model(ids)
    for h in handles:
        h.remove()
    packed = pack_chunks(dict(buf), n_layers=L)  # [2, 10, L, D]
    for b in range(L):
        torch.testing.assert_close(glp.block_chunk(buf, b, L), packed[:, :, b].reshape(-1, D_CHUNK))
    r = residual_stream(packed.reshape(-1, L, D_CHUNK))
    assert r.shape == (20, L, 2048)  # n_layers / d_model follow the traces, not GPT-2's 12 x 768


def test_llama_bos_queries():
    from specdec_af.analysis.benchmarks import BOS_ID, EOS_ID, TEACHER, build_queries
    assert (BOS_ID, EOS_ID, TEACHER) == (128000, 128001, "llama")
    q = build_queries([5, 6], [7, 8])
    assert q == [([128000, 5, 6, 7, 8], 2, 7), ([128000, 5, 6, 7, 8], 3, 8)]
    assert build_queries([], [9]) == [([128000, 9], 0, 9)]
    q = build_queries(list(range(1, 300)), [900, 901], max_len=16)
    seq = q[0][0]
    assert len(seq) == 16 and seq[0] == 128000 and seq[-2:] == [900, 901] and seq[q[0][1]] == 299 and seq[q[0][1] + 1] == 900
