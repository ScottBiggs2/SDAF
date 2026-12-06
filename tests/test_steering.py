"""Steering tooling (specdec_af/steering) on a random 2-layer Llama-3.2-1B-shaped model: gate G0 of
``steering_plan_1204.md``. ``SPECDEC_FAMILY=llama32_1b pytest tests/test_steering.py``.

A fake conditional prior (linear VAE, a velocity that depends on the window) stands in for the DiT, so the checks
are about plumbing and exactness: zero strength / identical windows give bit-identical outputs, the KV-cached loop
matches a teacher-forced forward, common noise cancels, the inpaint clamp holds, writes stay in their columns.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from specdec_af.models.family import SPEC

pytestmark = pytest.mark.skipif(SPEC.name != "llama32_1b", reason="needs SPECDEC_FAMILY=llama32_1b")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from specdec_af.ldm.data import ConditionConfig, ConditionSampler  # noqa: E402
from specdec_af.ldm.dit import LatentInterface  # noqa: E402
from specdec_af.ldm.flow import ancestral_sample, clamped_velocity, partial_ancestral  # noqa: E402
from specdec_af.models.chunk_index import D_CHUNK  # noqa: E402
from specdec_af.models.chunk_norm import ChunkNorm  # noqa: E402
from specdec_af.steering import fit as sfit  # noqa: E402
from specdec_af.steering import sources as S  # noqa: E402
from specdec_af.steering.hooks import GenConfig, StepCtx, SteerHooks, generate, teacher_forced  # noqa: E402
from specdec_af.steering.manifold import ManifoldRecorder, prior_loss, summarize  # noqa: E402
from specdec_af.steering.prior import DiTPrior  # noqa: E402

L, V, W, DL = 2, 1000, 48, 16
P = 12          # prompt length
MIN = 4


@pytest.fixture(scope="module")
def model():
    cfg = LlamaConfig(vocab_size=V, hidden_size=2048, intermediate_size=8192, num_hidden_layers=L,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=64, tie_word_embeddings=True,
                      max_position_embeddings=512)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).eval()
    m.set_attn_implementation("eager")
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture
def hooks(model):
    h = SteerHooks(model)
    yield h
    h.remove()


class LinearVAE(nn.Module):
    def __init__(self, d=DL):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.d_latent = d
        self.E = nn.Parameter(torch.randn(D_CHUNK, d, generator=g) / D_CHUNK ** 0.5, requires_grad=False)
        self.Dm = nn.Parameter(torch.randn(d, D_CHUNK, generator=g) / d ** 0.5 * 0.05, requires_grad=False)

    def encode(self, x):
        mu = x @ self.E
        return mu, torch.full_like(mu, -1.0)

    def decode(self, z, bid):
        return torch.tanh(z) @ self.Dm      # non-linear, so the JVP is not trivially the difference


class FakeLDM(nn.Module):
    """Velocity ``0.5 x + (1 + t) * ctx``, ctx = mean embedding of the visible window (depends on the condition)."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(4)
        self.latents = LatentInterface(L, DL)
        self.latents.mean.normal_(generator=g)
        self.latents.std.uniform_(0.5, 2.0, generator=g)
        self.emb = nn.Parameter(torch.randn(V, DL, generator=g) * 0.3, requires_grad=False)

    def encode(self, cond):
        vis = cond["visible"].float()[..., None]
        return (self.emb[cond["ids"]] * vis).sum(1) / vis.sum(1).clamp_min(1)

    def forward(self, x, t, cond, *, ctx=None, dit=None):
        ctx = self.encode(cond) if ctx is None else ctx
        return 0.5 * x + (1 + t[..., None]) * ctx[:, None, :]


@pytest.fixture(scope="module")
def prior():
    sampler = ConditionSampler(ConditionConfig(W=W, mask_id=V - 1))
    return DiTPrior(FakeLDM(), None, LinearVAE(), ChunkNorm(n_layers=L), sampler, steps=4, seed=0)


def _prompt(seed=5, n=P):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, V - 2, (n,), generator=g)


GC = GenConfig(n_new=8, min_pos=MIN, max_pos=W - 1, eos_ids=())


# -- flow helpers ----------------------------------------------------------------------------------------------

def test_tied_ancestral_groups_identical():
    v = lambda x, t: 0.3 * x
    noise = torch.randn(3, L, DL).repeat(2, 1, 1)
    out = ancestral_sample(v, noise, steps=5, generator=torch.Generator().manual_seed(1), tie=2)
    assert torch.equal(out[:3], out[3:])


def test_partial_ancestral_t0_zero_and_clamp():
    v = lambda x, t: 0.3 * x + 1.0
    z0 = torch.randn(2, L, DL)
    assert torch.equal(partial_ancestral(v, z0, 0.0, steps=3, eps=torch.randn_like(z0)), z0)
    clamp = torch.tensor([True, False])
    seen = []

    def spy(x, t):
        seen.append((x[:, 0].clone(), t[:, 0].clone()))
        return v(x, t)
    partial_ancestral(clamped_velocity(spy, z0, clamp), z0, 0.6, steps=3, eps=torch.randn_like(z0))
    for x0, t0 in seen:
        assert torch.equal(x0, z0[:, 0]) and (t0 == 0).all()


# -- hooks and generation --------------------------------------------------------------------------------------

def test_zero_alpha_is_clean(model, hooks):
    src = S.Constant({1: (None, torch.randn(2048))})
    pr = _prompt()
    clean = generate(model, hooks, pr, torch.zeros(2), None, GC)
    zero = generate(model, hooks, pr, torch.zeros(2), src, GC)
    assert torch.equal(clean["tokens"], zero["tokens"])
    tok = torch.cat([pr, clean["tokens"][0]])[None]
    a = teacher_forced(model, hooks, tok, torch.zeros(1), None, min_pos=MIN)["logits"]
    b = teacher_forced(model, hooks, tok, torch.zeros(1), src, min_pos=MIN)["logits"]
    assert torch.equal(a, b)


def test_kv_cache_matches_teacher_forced(model, hooks):
    v = torch.randn(2048)
    v = v / v.norm() * 30
    src = S.Constant({0: (None, v), 1: (torch.randn(2048) * 0.5, v)})
    pr = _prompt(seed=7)
    out = generate(model, hooks, pr, torch.tensor([0.0, 1.0]), src, GC)
    for b, a in enumerate((0.0, 1.0)):
        row = torch.cat([pr, out["tokens"][b]])[None]
        cfg_min = P - 1   # generate acts from the last prompt position on
        lg = teacher_forced(model, hooks, row, torch.tensor([a]), src, min_pos=cfg_min)["logits"][0]
        pred = lg[P - 1:-1].argmax(-1)
        assert torch.equal(pred, out["tokens"][b]), b
    assert not torch.equal(out["tokens"][0], out["tokens"][1])


def test_writes_stay_in_columns(model, hooks):
    src = S.Constant({0: (None, torch.randn(2048) * 10)})
    tok = _prompt(n=20)[None]
    a = teacher_forced(model, hooks, tok, torch.ones(1), None, min_pos=MIN)["logits"]
    b = teacher_forced(model, hooks, tok, torch.ones(1), src, min_pos=10)["logits"]
    assert torch.equal(a[:, :10], b[:, :10])
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_live_chunk_matches_modules(model, hooks):
    tok = _prompt(n=16)[None]
    st = teacher_forced(model, hooks, tok, torch.zeros(1), None, min_pos=MIN)["st"]
    c = hooks.live_chunks(st)
    assert c.shape == (1, 16 - MIN, L, D_CHUNK)
    from specdec_af.models.chunk_index import SLOT_OFFSETS
    s, e = SLOT_OFFSETS["mlp_proj_out"]
    assert torch.equal(c[0, :, 1, s:e], st["out"][(1, "mlp_proj_out")][0])


# -- sources ---------------------------------------------------------------------------------------------------

def _ctx(model, hooks, tok, alphas, live=False):
    pos = torch.arange(MIN, tok.shape[1])
    ctx = StepCtx(tokens=tok, pos=pos, alphas=alphas, step=0)
    if live:
        ctx.live = hooks.live_chunks(teacher_forced(model, hooks, tok, alphas, None, min_pos=MIN)["st"])
    return ctx


def _allzero(w):
    return all((da is None or not da.any()) and not dm.any() for da, dm in w.values())


def test_contrast_identity_cf_is_zero(model, hooks, prior):
    tok = _prompt(n=14)[None].repeat(2, 1)
    ctx = _ctx(model, hooks, tok, torch.tensor([1.0, 2.0]))
    assert _allzero(S.Contrast(prior, S.Counterfactual(), [0, 1]).writes(ctx))
    w = S.Contrast(prior, S.Counterfactual(insert=(11, 12, 13)), [0, 1]).writes(ctx)
    assert not _allzero(w)
    assert torch.allclose(w[1][1][1], 2 * w[1][1][0], atol=1e-6)     # rows share noise: alpha scales one delta


def test_counterfactual_insert_and_replace():
    tok = torch.tensor([[7, 1, 2, 3, 2]])
    cf = S.Counterfactual(insert=(9, 9), at=1)
    assert cf(tok).tolist() == [[7, 9, 9, 1, 2, 3, 2]] and cf.shift == 2
    cf = S.Counterfactual(replace={2: 5}, replace_from=3)
    assert cf(tok).tolist() == [[7, 1, 2, 3, 5]] and cf.shift == 0


def test_tangent_zero_and_jvp(model, hooks, prior):
    tok = _prompt(n=14)[None]
    ctx = _ctx(model, hooks, tok, torch.ones(1), live=True)
    assert _allzero(S.Tangent(prior, S.Counterfactual(), [0, 1]).writes(ctx))
    cf = S.Counterfactual(insert=(11, 12))
    wj = S.Tangent(prior, cf, [1], t_s=0.2).writes(ctx)
    # finite difference at a small step reproduces the JVP
    src = S.Tangent(prior, cf, [1], t_s=0.2, jvp=False)
    mu, dz = src.dz(ctx)
    h = 1e-3
    fd = (prior.decode_block(mu[:, 1] + h * dz[:, 1], 1) - prior.decode_block(mu[:, 1], 1)) / h
    from specdec_af.models.chunk_index import SLOT_OFFSETS
    s, e = SLOT_OFFSETS["mlp_proj_out"]
    assert torch.allclose(wj[1][1][0], fd[:, s:e], atol=1e-3, rtol=1e-2)


def test_path_zero_strength_is_zero(model, hooks, prior):
    tok = _prompt(n=14)[None].repeat(2, 1)
    ctx = _ctx(model, hooks, tok, torch.tensor([0.0, 0.7]), live=True)
    w = S.PathSteer(prior, S.Counterfactual(insert=(11,)), [0, 1], t_star=0.5).writes(ctx)
    assert not w[1][1][0].any() and w[1][1][1].any()


def test_project_inpaint(model, hooks, prior):
    tok = _prompt(n=14)[None].repeat(2, 1)
    ctx = _ctx(model, hooks, tok, torch.tensor([0.0, 1.0]), live=True)
    vec = torch.randn(2048) * 5
    w = S.ProjectInpaint(prior, vec, 1, t0=0.5, ref="paired").writes(ctx)
    assert not w[1][1][0].any() and w[1][1][1].any()
    w = S.ProjectInpaint(prior, vec, 1, t0=0.5, ref="live").writes(ctx)
    assert set(w) == {1}


def test_substitute_mode(model, hooks, prior):
    tok = _prompt(n=14)[None]
    ctx = _ctx(model, hooks, tok, torch.ones(1))
    src = S.Substitute(prior, None, [1])
    w = src.writes(ctx)
    assert src.mode == "sub" and w[1][1].shape == (1, 14 - MIN, 2048)


# -- fitting, generation with DiT sources, manifold ------------------------------------------------------------

def test_diffmean_and_amortize(model, hooks, prior):
    rows = [_prompt(seed=s, n=10 + s) for s in range(3)]
    f = sfit.fit_diffmean(model, hooks, rows, rows, min_pos=1)
    assert not f["resid"].any() and (f["rnorm"] > 0).all()
    f2 = sfit.fit_diffmean(model, hooks, rows[:2], rows[2:], min_pos=1)
    src = sfit.diffmean_source(f2, [1])
    assert abs(float(src.vecs[1][1].norm()) - float(f2["rnorm"][1])) < 1e-3
    am = sfit.amortize(model, hooks, S.Contrast(prior, S.Counterfactual(insert=(11,)), [0, 1]),
                       [_prompt(seed=9, n=16)], min_pos=MIN, max_pos=W - 1)
    assert set(am.vecs) == {0, 1} and am.vecs[1][1].norm() > 0


@pytest.mark.parametrize("kind", ["contrast", "tangent", "path"])
def test_generate_with_dit_sources(model, hooks, prior, kind):
    cf = S.Counterfactual(insert=(11, 12))
    src = {"contrast": S.Contrast(prior, cf, [1]), "tangent": S.Tangent(prior, cf, [1]),
           "path": S.PathSteer(prior, cf, [1])}[kind]
    rec = ManifoldRecorder(prior, fd_layers=(1,))
    pr = _prompt(seed=11)
    out = generate(model, hooks, pr, torch.tensor([0.0, 1.0]), src, GC, recorder=rec)
    clean = generate(model, hooks, pr, torch.zeros(1), None, GC)
    assert torch.equal(out["tokens"][0], clean["tokens"][0])        # alpha = 0 row is the clean run
    res = rec.result()
    assert res["mu"].shape[1:] == (L, DL) and res["rel"].shape[1] == L
    full = torch.cat([pr[None].repeat(2, 1), out["tokens"]], 1)
    loss = prior_loss(prior, res["mu"], full, res["row"], res["pos"])
    s = summarize(res, clean=res, loss=loss, clean_loss=loss)
    assert abs(s["prior_loss_z_all"]) < 1e-6 and s["fd_resid_1"] < 1e-6


def test_sampling_alpha_zero_row_matches_clean(model, hooks):
    cfg = GenConfig(n_new=8, min_pos=MIN, max_pos=W - 1, eos_ids=(), temperature=1.0, seed=3)
    src = S.Constant({1: (None, torch.randn(2048) * 20)})
    pr = _prompt(seed=13)
    clean = generate(model, hooks, pr, torch.zeros(1), None, cfg)
    out = generate(model, hooks, pr, torch.tensor([0.0, 1.0, 0.0]), src, cfg)
    assert torch.equal(out["tokens"][0], clean["tokens"][0]) and torch.equal(out["tokens"][2], clean["tokens"][0])


def test_max_pos_guard(model, hooks):
    src = S.Constant({1: (None, torch.randn(2048))})
    with pytest.raises(ValueError):
        generate(model, hooks, _prompt(), torch.ones(1), src, GenConfig(n_new=60, min_pos=MIN, max_pos=W - 1))


def test_only_sde_sampler_is_used(model, hooks, prior, monkeypatch):
    """Every DiT draw goes through the g* ancestral SDE: the ODE entry points raise, and each sampling source makes
    stochastic ancestral steps (z drawn) with a positive step count."""
    import specdec_af.ldm.flow as flow
    import specdec_af.steering.prior as sp

    def boom(*a, **k):
        raise AssertionError("ODE sampler called")
    monkeypatch.setattr(flow, "euler_sample", boom)
    monkeypatch.setattr(flow, "em_sample", boom)
    calls = {"step": 0, "noisy": 0}
    real = flow.ancestral_step

    def spy(x, t, s, v, z):
        calls["step"] += 1
        calls["noisy"] += z is not None
        return real(x, t, s, v, z)
    monkeypatch.setattr(flow, "ancestral_step", spy)
    tok = _prompt(n=14)[None].repeat(2, 1)
    cf = S.Counterfactual(insert=(11, 12))
    for src, live in ((S.Contrast(prior, cf, [0, 1]), False), (S.Substitute(prior, cf, [1]), False),
                      (S.PathSteer(prior, cf, [1]), True), (S.ProjectInpaint(prior, torch.randn(2048), 1), True)):
        calls.update(step=0, noisy=0)
        src.writes(_ctx(model, hooks, tok, torch.tensor([0.5, 1.0]), live=live))
        assert calls["step"] > 0 and calls["noisy"] > 0, type(src).__name__
    assert sp.ancestral_sample is flow.ancestral_sample


# -- 12-05: residual injection, consistent projection ------------------------------------------------------------

def test_resid_contrast_is_summed_block_deltas(model, hooks, prior):
    tok = _prompt(n=14)[None].repeat(2, 1)
    ctx = _ctx(model, hooks, tok, torch.tensor([1.0, 2.0]))
    cf = S.Counterfactual(insert=(11, 12))
    assert _allzero(S.Contrast(prior, S.Counterfactual(), [1], inject="resid").writes(ctx))
    w_r = S.Contrast(prior, cf, [1], inject="resid").writes(ctx)
    w_b = S.Contrast(prior, cf, [0, 1]).writes(ctx)
    assert set(w_r) == {1} and w_r[1][0] is None
    tot = sum(da + dm for da, dm in w_b.values())
    assert torch.allclose(w_r[1][1], tot, atol=1e-5)
    with pytest.raises(ValueError):
        S.Contrast(prior, cf, [0, 1], inject="resid")


def test_resid_tangent_is_summed_block_fields(model, hooks, prior):
    tok = _prompt(n=14)[None]
    ctx = _ctx(model, hooks, tok, torch.ones(1), live=True)
    cf = S.Counterfactual(insert=(11, 12))
    w_r = S.Tangent(prior, cf, [1], t_s=1.0, inject="resid").writes(ctx)
    w_b = S.Tangent(prior, cf, [0, 1], t_s=1.0).writes(ctx)
    assert torch.allclose(w_r[1][1], sum(da + dm for da, dm in w_b.values()), atol=1e-5)


def test_project_consequence(model, hooks, prior):
    tok = _prompt(n=14)[None].repeat(2, 1)
    vec = torch.randn(2048) * 20
    src = S.ProjectConsequence(prior, vec, 0, t0=0.5)
    ctx = _ctx(model, hooks, tok, torch.tensor([0.0, 1.0]), live=True)
    from specdec_af.steering.hooks import _probe
    cols = ctx.pos
    ctx.live_steered = _probe(model, hooks, cols, tok, None, 0, src.probe_writes(ctx))
    assert torch.equal(ctx.live_steered[0], ctx.live[0]) and not torch.equal(ctx.live_steered[1], ctx.live[1])
    # the steered block-0 write and the recomputed block 1 both differ
    w = src.writes(ctx)
    assert set(w) == {0} and not w[0][1][0].any() and w[0][1][1].any()
    d = src.diag_per_row()
    assert d.shape == (2, L) and float(d[0].abs().max()) == 0.0 and float(d[1, 1]) > 0


def test_generate_project_consequence_and_resid(model, hooks, prior):
    pr = _prompt(seed=21)
    clean = generate(model, hooks, pr, torch.zeros(1), None, GC)
    for src in (S.ProjectConsequence(prior, torch.randn(2048) * 20, 1),
                S.Contrast(prior, S.Counterfactual(insert=(11,)), [1], inject="resid"),
                S.Tangent(prior, S.Counterfactual(insert=(11,)), [1], t_s=1.0, inject="resid")):
        out = generate(model, hooks, pr, torch.tensor([0.0, 3.0]), src, GC)
        assert torch.equal(out["tokens"][0], clean["tokens"][0]), type(src).__name__


def test_sde_only_new_sources(model, hooks, prior, monkeypatch):
    import specdec_af.ldm.flow as flow
    monkeypatch.setattr(flow, "euler_sample", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ODE")))
    n = {"noisy": 0}
    real = flow.ancestral_step

    def spy(x, t, s, v, z):
        n["noisy"] += z is not None
        return real(x, t, s, v, z)
    monkeypatch.setattr(flow, "ancestral_step", spy)
    tok = _prompt(n=14)[None].repeat(2, 1)
    S.Contrast(prior, S.Counterfactual(insert=(11,)), [1], inject="resid").writes(_ctx(model, hooks, tok, torch.ones(2)))
    assert n["noisy"] > 0
    n["noisy"] = 0
    src = S.ProjectConsequence(prior, torch.randn(2048), 1)
    ctx = _ctx(model, hooks, tok, torch.ones(2), live=True)
    ctx.live_steered = ctx.live.clone()
    src.writes(ctx)
    assert n["noisy"] > 0


def test_grid_overrides():
    from specdec_af.steering.axbench_mini import parse_grid_over
    g = parse_grid_over(["rcontrast_instr@B7=0,1,2.5", "diffmean@F=0.1"])
    assert g == {"rcontrast_instr@B7": [0.0, 1.0, 2.5], "diffmean@F": [0.1]}
