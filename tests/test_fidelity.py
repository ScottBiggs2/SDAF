"""Fidelity suite (specdec_af/analysis/fidelity.py) on a random 2-layer Llama-3.2-1B-shaped model.

``SPECDEC_FAMILY=llama32_1b pytest tests/test_fidelity.py``. Exactness checks use an identity "VAE" (mu = x,
decode = z), which must reproduce the clean forward in every condition; plumbing checks use a random linear VAE,
a fake DiT and a random TopK SAE.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from specdec_af.models.family import SPEC

pytestmark = pytest.mark.skipif(SPEC.name != "llama32_1b", reason="needs SPECDEC_FAMILY=llama32_1b")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from specdec_af.analysis import fidelity as fid  # noqa: E402
from specdec_af.analysis.fidelity_report import report  # noqa: E402
from specdec_af.analysis.sae_baseline import TopKSAE  # noqa: E402
from specdec_af.analysis.stats import bootstrap_ci, cluster_bootstrap, cluster_bootstrap_stat  # noqa: E402
from specdec_af.models.chunk_index import D_CHUNK  # noqa: E402
from specdec_af.models.chunk_norm import ChunkNorm  # noqa: E402

L, V, T = 2, 1000, 28
SUB_MIN = 4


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


class IdentityVAE(nn.Module):
    d_latent = D_CHUNK

    def encode(self, x):
        return x, torch.full_like(x, -10.0)

    def decode(self, z, bid):
        return z


class LinearVAE(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        g = torch.Generator().manual_seed(3)
        self.d_latent = d
        self.E = nn.Parameter(torch.randn(D_CHUNK, d, generator=g) / D_CHUNK ** 0.5, requires_grad=False)
        self.Dm = nn.Parameter(torch.randn(d, D_CHUNK, generator=g) / d ** 0.5 * 0.05, requires_grad=False)

    def encode(self, x):
        mu = x @ self.E
        return mu, torch.full_like(mu, -1.0)

    def decode(self, z, bid):
        return z @ self.Dm


class _FakeLDM:
    """``sample`` returns a fixed linear map of the noise (a 'generator' with no conditioning)."""

    def sample(self, cond, noise, *, steps, cfg_w, dit, sampler="ode", generator=None):
        if sampler == "sde":   # stochastic stand-in: fresh noise from the per-sample generator
            return 0.1 * noise + 0.01 * torch.randn(noise.shape, generator=generator).to(noise.device)
        return 0.1 * noise


def _sampler():
    from specdec_af.ldm.data import ConditionConfig, ConditionSampler
    return ConditionSampler(ConditionConfig(W=T, mask_id=V - 1))


def _tokens(n=3, seed=5):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randint(1, V - 2, (n, T), generator=g)
    tok[:, 0] = 7  # stand-in BOS id (the real BOS id is outside this vocab)
    lengths = torch.tensor([T, T - 3, T - 7])[:n]
    return tok, lengths


def _engine(model, vae, *, dit=False, sae=False, **cfgkw):
    kw = dict(probe_per_seq=4, single_per_seq=3, fd_layers=(0, 1), fd_treated_layers=(1,), fd_treated=("P1", "B1"),
              micro=64) | cfgkw
    d = None
    dit_kind, dit_seed = kw.pop("dit_kind", "ode"), kw.pop("dit_seed", 0)
    cfg = fid.FidelityConfig(**kw)
    if dit:
        d = fid.DiTHandle.from_parts(_FakeLDM(), None, _sampler(), steps=2, seed=dit_seed, kind=dit_kind)
    saes = None
    if sae:
        g = torch.Generator().manual_seed(9)
        saes = [TopKSAE(torch.randn(64, 2048, generator=g) / 45, torch.zeros(64), torch.randn(64, 2048, generator=g) / 8,
                        torch.zeros(2048), k=4) for _ in range(L)]
    e = fid.Engine(model, vae=vae, chunk_norm=ChunkNorm(n_layers=L), dit=d, saes=saes, cfg=cfg)
    tok, ln = _tokens()
    e.calib = fid.calibrate(e, tok, ln, p_min=SUB_MIN, batch=2)
    return e


def _run(e, names, tok=None, ln=None):
    tok, ln = (tok, ln) if tok is not None else _tokens()
    conds = [fid.parse_cond(n, L) for n in fid.expand(names, L)]
    bank = e.prepare(tok, ln, torch.arange(tok.shape[0]), sub_min=SUB_MIN, conds=conds, batch_key=0)
    return bank, {c.name: e.run(bank, c) for c in conds}


# -- parsing -------------------------------------------------------------------------------------------------

def test_parse_conditions():
    c = fid.parse_cond("vae.P1", L)
    assert c.active == {0, 1} and c.scope == "P" and c.slots == "write"
    assert fid.parse_cond("vae.F", L).active == {0, 1}
    assert fid.parse_cond("dit.B1:mlp@p", L).single
    assert fid.parse_cond("vae.B0:kv", L).source == "vae_tf"           # slot splices are teacher-forced
    assert fid.parse_cond("vae.T", L).source == "vae_tf"
    # noise chains (noise_*.P_b) are valid since 12-04 (complete-stack baselines); ablations stay single-block
    for bad in ("sae.B0", "meanabl.P1", "zero.P1", "vae.B5", "vae_tf.P1:kv", "dit.T@p", "foo.B0", "noise_iso_sae.B0",
                "noise_cov_sae.P1"):
        with pytest.raises(ValueError):
            fid.parse_cond(bad, L)
    assert fid.parse_cond("sae.P1:mlp", L).active == {0, 1}
    for kind in ("core", "full", "smoke", "base_sae", "mlp", "fd"):
        for n in fid.preset(kind, L):
            fid.parse_cond(n, L)


# -- exactness ----------------------------------------------------------------------------------------------

def test_identity_vae_reproduces_clean_everywhere(model):
    e = _engine(model, IdentityVAE())
    names = ["identity.B0", "identity.F", "vae.B0", "vae.B1", "vae.P1", "vae_tf.P1", "vae.T", "vae.B0:mlp",
             "vae_tf.B0:kv", "vae_tf.B1:ln1", "vae_tf.B0:gateup", "vae.B1@p", "vae.F@p"]
    bank, out = _run(e, names)
    ce_clean = out["clean"]["tok"]["ce"]
    for n in names:
        tk = out[n]["tok"]
        assert float(tk["kl_pq"].abs().max()) < 1e-6, (n, float(tk["kl_pq"].abs().max()))
        assert float(tk["top1"].min()) == 1.0, n
        if not n.endswith("@p"):
            torch.testing.assert_close(tk["ce"], ce_clean, atol=1e-4, rtol=1e-4)
    # drift is zero when nothing changed; the residual is unchanged
    ps = out["vae.P1"]["per_seq"]
    assert float(ps["drift_kl"].abs().max()) < 1e-3 and float(ps["res_sq"].max()) < 1e-6


def test_single_position_is_localized(model):
    """@p at the first eligible position equals @all there (nothing earlier is substituted in either run);
    later positions differ under a lossy VAE."""
    e = _engine(model, LinearVAE(), single_per_seq=100)
    bank, out = _run(e, ["vae.B0", "vae.B0@p"])
    seq, pos = out["vae.B0@p"]["single_idx"]
    first = pos == SUB_MIN
    j = bank["score_row"][seq[first], pos[first]].cpu()
    torch.testing.assert_close(out["vae.B0@p"]["tok"]["ce"][first], out["vae.B0"]["tok"]["ce"][j], atol=1e-4, rtol=1e-4)
    later = (pos > SUB_MIN + 3)
    jl = bank["score_row"][seq[later], pos[later]].cpu()
    assert float((out["vae.B0@p"]["tok"]["ce"][later] - out["vae.B0"]["tok"]["ce"][jl]).abs().max()) > 1e-3
    # positions before sub_min are never substituted, so they are never scored either
    assert int(bank["score_idx"][1].min()) >= SUB_MIN


def test_free_running_equals_teacher_forced_only_for_a_perfect_vae(model):
    _, out = _run(_engine(model, IdentityVAE()), ["vae.P1", "vae_tf.P1"])
    torch.testing.assert_close(out["vae.P1"]["tok"]["ce"], out["vae_tf.P1"]["tok"]["ce"], atol=1e-5, rtol=1e-5)
    _, out = _run(_engine(model, LinearVAE()), ["vae.P1", "vae_tf.P1"])
    assert float((out["vae.P1"]["tok"]["ce"] - out["vae_tf.P1"]["tok"]["ce"]).abs().max()) > 1e-4


def test_mlp_only_chains_exact_for_identity_and_sae_reads_live_input(model, tmp_path):
    e = _engine(model, IdentityVAE(), sae=True)
    names = ["identity.F:mlp", "vae.P1:mlp", "vae_tf.P1:mlp", "vae.B1:mlp@p"]
    bank, out = _run(e, names)
    for n in names:
        assert float(out[n]["tok"]["kl_pq"].abs().max()) < 1e-6, n
    fvu = bank["per_seq"]["mlp/vae_tf/sq"].sum(0) / bank["per_seq"]["mlp/vae_tf/dm"].sum(0)
    assert float(fvu.max()) < 1e-8
    assert float((bank["per_seq"]["mlp/sae/sq"].sum(0)).min()) > 0      # the random SAE is lossy
    # the SAE chain applies SAE_1 to the LIVE (already perturbed) m_1, not the banked clean one
    seen = {}
    orig = e.saes[1].forward

    def spy(x):
        seen.setdefault("x", []).append(x.clone())
        return orig(x)
    e.saes[1].forward = spy
    try:
        e.run(bank, fid.parse_cond("sae.P1:mlp", L))
    finally:
        e.saes[1].forward = orig
    m_clean = bank["m"][:, 1]
    assert float((seen["x"][-1] - m_clean).abs().max()) > 1e-4


def test_mlp_preset_runs_and_reports(model, tmp_path):
    e = _engine(model, LinearVAE(), dit=True, sae=True)
    names = [n for n in fid.expand(["preset:mlp"], L) if n != "teacher_bf16"]
    conds = [fid.parse_cond(n, L) for n in names]
    tok, ln = _tokens()
    sd = {"manifest": {"name": "toy", "sub_min": 1}, "tokens": tok, "lengths": ln, "target": None}
    out = fid.run_set(e, sd, conds, tmp_path / "toy", batch_size=2, meta={"model": "toy"}, sub_min=SUB_MIN,
                      log=lambda *a, **k: None)
    md = report(out).read_text()
    s = json.loads((out / "summary.json").read_text())
    assert s["meta"]["set"]["sub_min"] == SUB_MIN and s["meta"]["set"]["sub_min_set"] == 1
    assert {"sae", "vae_tf", "dit"} <= set(s["mlp_recon"]) and len(s["vae_rate_nats"]) == L
    assert "kl_ratio_vs_noise_iso_sae" in s["derived"]["sae.B1:mlp"]
    assert "frac_recovered_vs_zero" in s["derived"]["vae.B0:mlp"]
    assert "MLP output → MLP output" in md and "Chains" in md
    assert all("fd_raw" in v for v in s["fd"].values())


def test_sae_noise_matches_sae_error_norm(model):
    e = _engine(model, LinearVAE(), sae=True)
    conds = [fid.parse_cond(n, L) for n in ("clean", "noise_iso_sae.B1:mlp")]
    tok, ln = _tokens()
    bank = e.prepare(tok, ln, torch.arange(3), sub_min=SUB_MIN, conds=conds, batch_key=0)
    cap = {}
    orig = e._src_writes

    def spy(l, ri, ti):
        a, m = orig(l, ri, ti)
        cap["dm"] = (m - e.st["out"]["mlp_proj_out"][ri, ti]).norm(dim=-1)
        cap["sr"] = bank["sub_row"][ri, ti]
        return a, m
    e._src_writes = spy
    try:
        e.run(bank, conds[1])
    finally:
        e._src_writes = orig
    torch.testing.assert_close(cap["dm"], bank["err_sae"][cap["sr"], 1], atol=1e-3, rtol=1e-4)



def test_base_sae_preset_runs_without_vae(model):
    """STAGE=sae_base runs the SAE on the base model with no VAE / DiT: preset:base_sae (incl. the SAE-norm noise
    controls) must not ask for VAE latents (regression: jobs 2039716/7 failed with 'these conditions need a VAE')."""
    e = _engine(model, None, sae=True)
    bank, res = _run(e, ["preset:base_sae"])
    assert bank["latent_sources"] == []
    for name, r in res.items():
        assert torch.isfinite(r["tok"]["ce"]).all(), name

# -- plumbing ----------------------------------------------------------------------------------------------

def test_all_sources_run_finite_and_report(model, tmp_path):
    e = _engine(model, LinearVAE(), dit=True, sae=True)
    names = ["preset:smoke", "dit.P1", "dit_null.F", "dit_shuf.T", "vae_sample.T", "dit.B1:kv", "noise_cov.B1",
             "sae.B1:mlp", "meanabl.B1:mlp"]
    names = [n for n in fid.expand(names, L) if n != "teacher_bf16"]
    conds = [fid.parse_cond(n, L) for n in names]
    tok, ln = _tokens()
    sd = {"manifest": {"name": "toy", "sub_min": SUB_MIN}, "tokens": tok, "lengths": ln,
          "target": torch.zeros(tok.shape, dtype=torch.bool).index_fill_(1, torch.tensor([T - 9]), True)}
    out = fid.run_set(e, sd, conds, tmp_path / "toy", batch_size=2, meta={"model": "toy"}, log=lambda *a, **k: None)
    A = np.load(out / "arrays.npz")
    for n in names:
        if n == "clean":
            continue
        key = f"single/{n}/ce" if n.endswith("@p") else f"tok/{n}/ce"
        assert key in A and np.isfinite(A[key]).all(), n
    md = report(out)
    s = json.loads((out / "summary.json").read_text())
    assert md.exists() and "dce" in s["token"]["vae.B0"]["all"]
    assert s["fd"] and all(np.isfinite(v["fd"]) and v["fd"] >= -1e-6 for v in s["fd"].values())
    assert "frac_recovered_vs_meanabl" in s["derived"]["vae.B0"]
    assert "lambada_item_acc" in s and "vae.B0" in s["lambada_item_acc"]
    # the lossy VAE perturbs, the identity splice does not
    assert s["token"]["vae.B0"]["all"]["kl_pq"]["est"] > 1e-4
    assert abs(s["token"]["identity.F"]["all"]["kl_pq"]["est"]) < 1e-6


def test_noise_matches_vae_error_norm(model):
    e = _engine(model, LinearVAE())
    conds = [fid.parse_cond(n, L) for n in ("clean", "noise_iso.B0")]
    tok, ln = _tokens()
    bank = e.prepare(tok, ln, torch.arange(3), sub_min=SUB_MIN, conds=conds, batch_key=0)
    captured = {}
    orig = e._src_writes

    def spy(l, ri, ti):
        a, m = orig(l, ri, ti)
        st = e.st
        captured["da"] = (a - st["out"]["attn_proj_out"][ri, ti]).norm(dim=-1)
        captured["dm"] = (m - st["out"]["mlp_proj_out"][ri, ti]).norm(dim=-1)
        captured["sr"] = bank["sub_row"][ri, ti]
        return a, m
    e._src_writes = spy
    try:
        e.run(bank, conds[1])
    finally:
        e._src_writes = orig
    err = bank["err"][captured["sr"], 0]
    torch.testing.assert_close(captured["da"], err[:, 0], atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(captured["dm"], err[:, 1], atol=1e-3, rtol=1e-4)


# -- math helpers --------------------------------------------------------------------------------------------

def test_gauss_kl():
    mu, lv = torch.randn(5, 8), torch.randn(5, 8)
    assert float(fid.gauss_kl(mu, lv, mu, lv).abs().max()) < 1e-6
    assert float(fid.gauss_kl(mu, lv, mu + 1, lv).min()) > 0


def test_token_metrics_identity_and_ranks():
    lp = torch.log_softmax(torch.randn(6, 50).double(), -1)
    gold = torch.randint(0, 50, (6,))
    m = fid.token_metrics(lp.clone(), lp, gold)
    assert float(m["kl_pq"].abs().max()) < 1e-9 and float(m["tv"].max()) < 1e-9
    assert m["top1"].min() == 1 and m["top5"].min() == 1 and m["rank_teacher"].max() == 0
    torch.testing.assert_close(m["ce"], -lp.gather(1, gold[:, None])[:, 0].float())


def test_cluster_bootstrap():
    x = torch.randn(400)
    cb = cluster_bootstrap(x, torch.ones(400), n_boot=1000)
    iid = bootstrap_ci(x, n_boot=1000)
    assert abs(cb["est"] - float(x.mean())) < 1e-9
    assert abs(cb["lo"] - iid[0]) < 0.05 and abs(cb["hi"] - iid[1]) < 0.05
    # clustered data: the cluster CI is wider than the iid one over tokens
    g = torch.Generator().manual_seed(0)
    eff = torch.randn(20, generator=g).repeat_interleave(50)
    tok = eff + 0.1 * torch.randn(1000, generator=g)
    seq = torch.arange(20).repeat_interleave(50)
    num = torch.zeros(20).index_add_(0, seq, tok)
    wide = cluster_bootstrap(num, torch.full((20,), 50.0), n_boot=1000)
    narrow = bootstrap_ci(tok, n_boot=1000)
    assert (wide["hi"] - wide["lo"]) > 3 * (narrow[1] - narrow[0])
    st = cluster_bootstrap_stat(torch.stack([num, torch.full((20,), 50.0)], 1), lambda s: s[:, 0] / s[:, 1], n_boot=500)
    assert abs(st["est"] - wide["est"]) < 1e-9


# -- decoding alignment ----------------------------------------------------------------------------------------

def test_decode_align_identity_matches_teacher(model):
    from specdec_af.analysis import decode_align as da
    e = _engine(model, IdentityVAE(), probe_per_seq=0, single_per_seq=0, attn_div=False, latent_drift=False,
                consistency=False)
    tok, _ = _tokens()
    prompts = tok[:, :8]
    res = da.run(e, prompts, [fid.parse_cond(n, L) for n in ("vae.F", "vae_tf.B1", "vae.T")], n_new=4, sub_min=SUB_MIN,
                 batch_size=2, log=lambda *a, **k: None)
    for n in ("vae.F", "vae_tf.B1", "vae.T"):
        assert res[n]["match"]["est"] == 1.0 and res[n]["first_div_median"] == 4, n
        assert res[n]["traj_kl"]["est"] < 1e-6 and res[n]["traj_top1"]["est"] == 1.0


def test_dit_cache_reuses_earlier_positions(model):
    e = _engine(model, LinearVAE(), dit=True, probe_per_seq=0, single_per_seq=0, attn_div=False, consistency=False)
    tok, _ = _tokens()
    c = fid.parse_cond("dit.F", L)
    b1 = e.prepare(tok[:, :10], torch.full((3,), 10), torch.arange(3), sub_min=SUB_MIN, conds=[c], batch_key=1,
                   minimal=True)
    b2 = e.prepare(tok[:, :11], torch.full((3,), 11), torch.arange(3), sub_min=SUB_MIN, conds=[c], batch_key=2,
                   minimal=True, z_cache=b1["z_dense"])
    torch.testing.assert_close(b2["z_dense"]["dit"][:, :10], b1["z_dense"]["dit"])
    assert float(b2["z_dense"]["dit"][:, 10].abs().sum()) > 0
    assert "vae_tf" not in b2["latent_sources"]


# -- 12-04 additions: sampler, noise chains, FD flags, calibration, latent dump -------------------------------

def test_new_presets_parse():
    for p in ("noise_chains_write", "noise_chains_mlp", "fd_blocks_B", "fd_blocks_P", "sampler"):
        names = fid.expand([f"preset:{p}"], L)
        assert [fid.parse_cond(n, L) for n in names]
    assert fid.parse_cond("noise_cov.P1", L).scope == "P"
    with pytest.raises(ValueError):
        fid.parse_cond("meanabl.P1", L)
    c = fid.parse_cond("noise_iso.F", L)          # F = the full chain P_{L-1}
    assert (c.scope, c.block) == ("P", L - 1)


def test_fd_overrides():
    import argparse
    a = argparse.Namespace(fd_layers=["all"], fd_treated_layers=["1"], fd_treated=["all"])
    o = fid._fd_overrides(a, L)
    assert o["fd_layers"] == tuple(range(L)) and o["fd_treated_layers"] == (1,)
    assert set(o["fd_treated"]) == {f"{s}{b}" for s in "BP" for b in range(L)}
    assert fid._fd_overrides(argparse.Namespace(fd_layers=None, fd_treated_layers=None, fd_treated=None), L) == {}


def test_noise_chain_at_block0_equals_single_block(model):
    e = _engine(model, LinearVAE())
    _, res = _run(e, ["noise_iso.B0", "noise_iso.P0", "noise_cov.P1"])
    for k in ("ce", "kl_pq"):
        torch.testing.assert_close(res["noise_iso.B0"]["tok"][k], res["noise_iso.P0"]["tok"][k])
    assert torch.isfinite(res["noise_cov.P1"]["tok"]["kl_pq"]).all()
    assert (res["noise_cov.P1"]["tok"]["kl_pq"] > 0).any()


def test_calibration_fields(model):
    e = _engine(model, LinearVAE())
    _, res = _run(e, ["vae.B1"])
    V_ = model.config.vocab_size
    for name in ("clean", "vae.B1"):
        t = res[name]["tok"]
        assert ((t["ent_q"] >= -1e-6) & (t["ent_q"] <= math.log(V_) + 1e-4)).all()
        assert ((t["conf_q"] > 0) & (t["conf_q"] <= 1 + 1e-6)).all()


def _dit_z(model, kind, seed):
    e = _engine(model, LinearVAE(), dit=True, dit_kind=kind, dit_seed=seed)
    bank, _ = _run(e, ["dit.B1"])
    return bank["z"]["dit"]


def test_sde_sampler_reproducible_and_seeded(model):
    z_ode = _dit_z(model, "ode", 0)
    torch.testing.assert_close(z_ode, _dit_z(model, "ode", 0), rtol=0, atol=0)
    z_sde = _dit_z(model, "sde", 0)
    torch.testing.assert_close(z_sde, _dit_z(model, "sde", 0), rtol=0, atol=0)
    assert not torch.equal(z_sde, z_ode)
    assert not torch.equal(_dit_z(model, "ode", 1), z_ode)


def test_dump_latents_fixed_positions_across_dit_seeds(model, tmp_path):
    outs = []
    for seed in (0, 1):
        e = _engine(model, LinearVAE(), dit=True, dit_seed=seed, dump_latents=5)
        tok, ln = _tokens()
        sd = {"manifest": {"name": "toy", "sub_min": SUB_MIN}, "tokens": tok, "lengths": ln, "target": None}
        conds = [fid.parse_cond(n, L) for n in ("clean", "dit.B1")]
        out = fid.run_set(e, sd, conds, tmp_path / f"s{seed}", batch_size=2, meta={"model": "toy"},
                          log=lambda *a, **k: None)
        outs.append(torch.load(out / "latents.pt"))
    a, b = outs
    assert a["mu"].shape[0] == 5 and a["z/dit"].shape == a["mu"].shape
    assert torch.equal(a["pos"], b["pos"]) and torch.equal(a["seq"], b["seq"]) and torch.equal(a["mu"], b["mu"])
    assert not torch.equal(a["z/dit"], b["z/dit"])
