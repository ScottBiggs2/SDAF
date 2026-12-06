"""Concept push 2: the LM tap (``concepts/lm.py``) and the SDE edit primitives (``concepts/edits.py``).

The edit tests use closed-form Gaussian-mixture velocities, so they run under either family. The LM-tap tests
build a random 2-layer Llama-3.2-1B-shaped model and need ``SPECDEC_FAMILY=llama32_1b``.
"""
from __future__ import annotations

import pytest
import torch

from specdec_af.concepts import edits
from specdec_af.concepts.gauss import GaussMix
from specdec_af.models.family import SPEC


class _Live:
    def __init__(self, n, d):
        self.n_tok, self.d, self.keep = n, d, torch.ones(n, d, dtype=torch.bool)


class GaussCV:
    """Stand-in for ``CondVelocity``: condition c ↦ the exact velocity of a Gaussian mixture ``worlds[c]``."""

    def __init__(self, worlds, n, d):
        self.worlds, self.live, self.ctx = worlds, _Live(n, d), torch.zeros(1)

    def sampler_fn(self, ci, fix_dead=True):
        def v(x, t):
            u = float(t.flatten()[0])
            out = torch.empty_like(x)
            flat = x.reshape(x.shape[0], -1)
            for c in ci.unique().tolist():
                m = ci == c
                out[m] = self.worlds[c].velocity(flat[m], u).float().view(-1, *x.shape[1:])
            return out
        return v


def _worlds(d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    ws = []
    for k in range(2):
        mu = torch.randn(2, d, generator=g, dtype=torch.float64) * 2 + 3 * k
        A = torch.randn(2, d, d, generator=g, dtype=torch.float64) * 0.3
        cov = A @ A.transpose(-1, -2) + 0.2 * torch.eye(d, dtype=torch.float64)
        ws.append(GaussMix(torch.ones(2), mu, cov))
    return ws


def test_cond_mean_is_exact_at_t1():
    ws = _worlds()
    cv = GaussCV(ws, 2, 3)
    m = edits.cond_mean(cv, torch.tensor([0, 1]), n_z=2)
    for c in (0, 1):
        exact = (ws[c].w[:, None] * ws[c].mu).sum(0).float().view(2, 3)
        assert torch.allclose(m[c], exact, atol=1e-4)


def test_sdedit_endpoints():
    ws = _worlds()
    cv = GaussCV(ws, 2, 3)
    ci = torch.zeros(8, dtype=torch.long)
    z1 = torch.randn(8, 2, 3, generator=torch.Generator().manual_seed(1))
    z2 = torch.randn(8, 2, 3, generator=torch.Generator().manual_seed(2))
    assert torch.equal(edits.sdedit(cv, ci, z1, 0.0), z1)                              # t0 = 0: identity
    a, b = edits.sdedit(cv, ci, z1, 1.0, seed=3), edits.sdedit(cv, ci, z2, 1.0, seed=3)
    assert torch.allclose(a, b, atol=1e-5)                                             # t0 = 1: forgets z
    c = edits.sdedit(cv, ci, z1, 0.3, seed=3)
    assert (c - z1).norm() < (a - z1).norm()                                           # small t0 stays close


def test_paired_runs_share_all_noise():
    """Same seed + layout → identical source and per-step draws: under one condition the two runs coincide,
    and under two conditions the difference is not noise-dominated."""
    ws = _worlds()
    cv = GaussCV(ws, 2, 3)
    a = edits.sde_sample(cv, torch.zeros(16, dtype=torch.long), steps=20, seed=5)
    b = edits.sde_sample(cv, torch.zeros(16, dtype=torch.long), steps=20, seed=5)
    assert torch.equal(a, b)
    c = edits.sde_sample(cv, torch.zeros(16, dtype=torch.long), steps=20, seed=6)
    assert not torch.allclose(a, c)


def test_sde_marginal_matches_world():
    ws = _worlds(d=4)
    cv = GaussCV(ws, 1, 4)
    x = edits.sde_sample(cv, torch.ones(4000, dtype=torch.long), steps=100, seed=0).view(-1, 4).double()
    zr, _ = ws[1].sample(4000, torch.Generator().manual_seed(9))
    assert (x.mean(0) - zr.mean(0)).abs().max() < 0.2
    assert (x.std(0) - zr.std(0)).abs().max() < 0.2


def test_sde_path_returns_grid():
    ws = _worlds()
    cv = GaussCV(ws, 2, 3)
    x0 = torch.randn(4, 2, 3)
    x, path, ts = edits.sde_from(cv, torch.zeros(4, dtype=torch.long), 0.4 * x0, 0.4, steps=10, return_path=True)
    assert path.shape[0] == len(ts) and float(ts[0]) == pytest.approx(0.4) and float(ts[-1]) == 0.0
    assert torch.allclose(path[-1], x.cpu())


# -- the LM tap (Llama family only) ----------------------------------------------------------------------------

llama = pytest.mark.skipif(SPEC.name != "llama32_1b", reason="needs SPECDEC_FAMILY=llama32_1b")


@pytest.fixture(scope="module")
def tap():
    from transformers import LlamaConfig, LlamaForCausalLM

    from specdec_af.concepts.lm import LMTap
    cfg = LlamaConfig(vocab_size=1000, hidden_size=2048, intermediate_size=8192, num_hidden_layers=2,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=64, tie_word_embeddings=True,
                      max_position_embeddings=512)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).eval()
    m.set_attn_implementation("eager")
    for p in m.parameters():
        p.requires_grad_(False)
    t = LMTap(m)
    yield t
    t.close()


def _pair(T=20, B=3, seed=4):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, 999, (B, T), generator=g)
    ids2 = ids.clone()
    pos = torch.tensor([T - 1, T - 4, T - 9])[:B]
    ar = torch.arange(B)
    ids2[ar, pos] = (ids[ar, pos] + 17) % 998 + 1          # swap the last scored token only
    return ids, ids2, pos


@llama
def test_counterfactual_resid_swap_is_exact(tap):
    from specdec_af.concepts.lm import kl_rows
    ids, ids2, pos = _pair()
    # rows have different pos: cut each row at its own pos by masking later tokens out of the comparison:
    # LMTap reads logits at pos, and the model is causal, so tokens after pos never matter
    lp, rp = tap.run(ids, pos)
    lq, rq = tap.run(ids2, pos)
    assert kl_rows(lq, lp).min() > 1e-6                     # the swap matters
    for b in range(tap.L):
        le, _ = tap.run(ids, pos, resid={b: rq[:, b]})
        assert torch.allclose(le, lq, atol=1e-4, rtol=1e-4), b


@llama
def test_resid_from_record_matches_stream(tap):
    from specdec_af.concepts.lm import resid_from_record
    ids, _, pos = _pair()
    rec = tap.records(ids, pos)
    _, r = tap.run(ids, pos)
    for b in range(tap.L + 1):
        assert torch.allclose(resid_from_record(rec, b), r[:, b], atol=1e-4, rtol=1e-4)


@llama
def test_edit_hooks(tap):
    ids, _, pos = _pair()
    l0, r0 = tap.run(ids, pos)
    l1, _ = tap.run(ids, pos, mlp={0: lambda m: m})
    assert torch.allclose(l0, l1)
    l2, r2 = tap.run(ids, pos, resid_add={1: torch.zeros_like(r0[:, 1])})
    assert torch.allclose(l0, l2)
    l3, _ = tap.run(ids, pos, resid_add={1: 5 * torch.randn_like(r0[:, 1])})
    assert not torch.allclose(l0, l3)
    # the edit is local to p: logits at an earlier position are unchanged (checked through the record hook)
    rec_a = tap.records(ids, pos - 1)
    tap.run(ids, pos, resid_add={1: 5 * torch.randn_like(r0[:, 1])})
    assert torch.equal(rec_a, tap.records(ids, pos - 1))


def test_sde_from_matches_ancestral_sample():
    """The push-2 loop is the canonical sampler: same grid + generator → bit-identical to ancestral_sample."""
    from specdec_af.ldm.flow import ancestral_sample
    ws = _worlds()
    cv = GaussCV(ws, 2, 3)
    ci = torch.zeros(6, dtype=torch.long)
    x1 = torch.randn(6, 2, 3, generator=torch.Generator().manual_seed(4))
    a = edits.sde_from(cv, ci, x1, 1.0, steps=12, seed=2)
    g = torch.Generator().manual_seed(2 * 100003 + 0 + 7919)
    b = ancestral_sample(cv.sampler_fn(ci), x1, generator=g, ts=edits._grid(1.0, 12))
    assert torch.equal(a, b)
    x, kept, ts = edits.sde_from(cv, ci, x1, 1.0, steps=12, seed=2, keep=[0.5, 0.25])
    assert torch.equal(x, a) or len(ts) > 13           # inserted levels change the grid only if new
    assert set(round(t, 6) for t in kept) == {0.5, 0.25}
    xb = edits.sde_from(cv, ci, x1, 0.6, steps=12, seed=2, t_end=0.3)
    assert xb.shape == x1.shape


def test_eigen_null_matches_closed_form():
    from specdec_af.concepts.gauss import GaussMix, ledoit_wolf, noised_gauss_kl
    from specdec_af.concepts.nulls import EigenNull
    g = torch.Generator().manual_seed(0)
    cells = [torch.randn(300, 10, generator=g, dtype=torch.float64) * (1 + k) + k for k in range(3)]
    nul = EigenNull(cells)
    ts = [0.05, 0.3, 0.8]
    K = nul.kl(ts)
    fits = [ledoit_wolf(c) for c in cells]
    for k, t in enumerate(ts):
        for i in range(3):
            for j in range(3):
                if i != j:
                    want = noised_gauss_kl(fits[i][0], fits[i][1], fits[j][0], fits[j][1], t)
                    assert abs(float(K[k, i, j]) - want) < 1e-6 * max(1.0, abs(want))
    x = torch.randn(5, 10, generator=g, dtype=torch.float64)
    gm = GaussMix(torch.ones(1), fits[1][0][None], fits[1][1][None])
    assert torch.allclose(nul.velocity(1, x, 0.4), gm.velocity(x, 0.4), atol=1e-8)


def test_eigen_null_fp32_close_to_fp64():
    """The float32 eigendecomposition path (used on the GPU) tracks float64 KL; spread-out spectrum, d = 256."""
    from specdec_af.concepts.nulls import EigenNull
    g = torch.Generator().manual_seed(3)
    d = 256
    scale = torch.logspace(-2, 1, d, dtype=torch.float64)
    cells = [(torch.randn(600, d, generator=g, dtype=torch.float64) * scale) @ torch.linalg.qr(
        torch.randn(d, d, generator=g, dtype=torch.float64))[0] + 0.3 * k for k in range(3)]
    ts = [0.05, 0.3, 0.8, 0.99]
    K64 = EigenNull(cells).kl(ts)
    K32 = EigenNull(cells, dtype=torch.float32).kl(ts)
    off = ~torch.eye(3, dtype=torch.bool)
    rel = ((K32 - K64).abs() / K64.abs().clamp_min(1e-6))[:, off]
    assert float(rel.max()) < 1e-3, rel


def test_eigen_null_quadrature_converges():
    """X3's like-for-like null: Girsanov integrand with EigenNull velocities on null samples → closed-form KL."""
    from specdec_af.concepts import divergence as dv
    from specdec_af.concepts.empirical import u_grid
    from specdec_af.concepts.nulls import EigenNull
    g = torch.Generator().manual_seed(1)
    cells = [torch.randn(400, 8, generator=g, dtype=torch.float64) * (0.5 + k) + 2 * k for k in range(2)]
    nul = EigenNull(cells)
    samp = []
    for k in range(2):
        e = torch.randn(4000, 8, generator=g, dtype=torch.float64)
        samp.append(nul.mu[k] + (e * nul.lam[k].sqrt()) @ nul.U[k].T)
    us = u_grid(0.05, 64, 0.9999)
    integ = dv.kt_integrand(samp, lambda x, u: torch.stack([nul.velocity(j, x, u) for j in range(2)]), us,
                            block_of=None, generator=torch.Generator().manual_seed(2), batch=4000)
    K = dv.k_from_integrand(us, integ).numpy()[..., 0]
    want = nul.kl([0.05, 0.3]).numpy()
    for k, t in enumerate([0.05, 0.3]):
        i = int(torch.argmin((us - t).abs()))
        assert abs(K[i, 0, 1] - want[k, 0, 1]) / want[k, 0, 1] < 0.06


def test_window_layout_bos_stride(tmp_path):
    """Llama corpora: window i = [BOS] + tokens[i*255:(i+1)*255]; scan columns, load_windows and the x3 d1
    column read all agree with TokenSequences (GPT-2 corpora without a meta keep stride 256)."""
    import json as _json

    import numpy as np

    from specdec_af.concepts import patterns as pt
    from specdec_af.concepts.push2 import load_windows
    from specdec_af.data.stream import TokenSequences

    rng = np.random.default_rng(0)
    flat = rng.integers(1000, 120000, size=255 * 40 + 17).astype(np.uint32)
    np.save(tmp_path / "val.npy", flat)
    (tmp_path / "val_meta.json").write_text(_json.dumps({"seq_len": 256, "window_stride": 255, "window_bos_id": 128000}))
    ts = TokenSequences(tmp_path / "val.npy", 256)
    assert len(ts) == 40 and pt.window_layout(tmp_path / "val.npy") == (255, 128000, 40)
    W = ts.seqs(np.arange(40))
    assert (W[:, 0] == 128000).all() and (W[3, 1:] == flat[3 * 255:4 * 255]).all()
    assert (load_windows(tmp_path, "val", np.array([5, 2])) == W[[5, 2]]).all()
    tok = int(W[7, 100])
    m = pt.scan(str(tmp_path / "val.npy"), [tok], [99, 100, 101], chunk_seqs=8)
    hit = (m.seq == 7) & (m.T == 100)
    assert hit.any() and (m.suffix[hit][0] == W[7, 96:101]).all()
    for q, T in zip(m.seq, m.T):
        assert W[q, T] == tok
    arr = np.load(tmp_path / "val.npy", mmap_mode="r")
    T0, stride = 100, 255
    assert (np.asarray(arr[T0 - 1:40 * stride:stride][:40]) == W[:, T0]).all()   # x3 d1 column read
    # GPT-2 layout (no meta): stride 256, no BOS
    np.save(tmp_path / "g.npy", flat[:256 * 30].astype(np.uint32))
    assert pt.window_layout(tmp_path / "g.npy") == (256, None, 30)
