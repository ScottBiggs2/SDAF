"""Family-agnostic pieces of the eval suite (run under any ``SPECDEC_FAMILY``; no model downloads):

  1. ``_downstream_metrics`` slices rows for a 128k vocab without changing the result.
  2. BOS-aware ``build_queries`` and the tokenizer boundary check of ``flatten`` (stub Llama-3-style BPE).
  3. GLP-compare statistics: FD against its closed form (incl. standardization), FVU / cosine / NMSE conventions,
     participation ratio, latent descriptors (active units, effective rank, floor dims).
  4. The W&B ``eval`` group helper is a no-op without a project and passes ``group="eval"`` otherwise.
  5. ``load_frozen_lm`` dispatches to the family's loader.
"""
from __future__ import annotations

import re

import pytest
import torch
import torch.nn.functional as F

from specdec_af.analysis import eval_results, glp_compare as glp
from specdec_af.analysis.benchmarks import build_queries, flatten
from specdec_af.evaluate import _downstream_block, _downstream_metrics, load_frozen_lm
from specdec_af.models.family import SPEC


def test_downstream_metrics_slices_large_vocab():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(150, 128256, generator=g), torch.randn(150, 128256, generator=g)
    chunked, whole = _downstream_metrics(a, b), _downstream_block(a, b)
    assert set(chunked) == set(whole)
    for k in whole:
        torch.testing.assert_close(chunked[k], whole[k])
    tv = 0.5 * (F.softmax(a[:5].double(), -1) - F.softmax(b[:5].double(), -1)).abs().sum(-1)
    torch.testing.assert_close(chunked["acceptance"][:5].double(), 1 - tv, atol=1e-6, rtol=0)


# -- tokenizer-aware queries ----------------------------------------------------------------------

class StubBPE:
    """Llama-3-like pre-tokenization (` ?word`, punctuation, spaces); every pre-token is ONE id (a merge)."""
    _re = re.compile(r" ?[A-Za-z0-9]+| ?[^A-Za-z0-9\s]+|\s+")

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [self.vocab.setdefault(t, 1000 + len(self.vocab)) for t in self._re.findall(text)]}


def test_bos_queries_explicit():
    bos = 128000
    assert build_queries([5, 6], [7, 8], bos_id=bos) == [([bos, 5, 6, 7, 8], 2, 7), ([bos, 5, 6, 7, 8], 3, 8)]
    assert build_queries([], [9], bos_id=bos) == [([bos, 9], 0, 9)]
    q = build_queries(list(range(1, 300)), [900, 901], max_len=16, bos_id=bos)
    seq, pos = q[0][0], q[0][1]
    assert len(seq) == 16 and seq[0] == bos and seq[-2:] == [900, 901]  # BOS survives left truncation
    assert seq[pos] == 299 and seq[pos + 1] == 900 and q[1][1] == pos + 1
    with pytest.raises(ValueError):
        build_queries([1], list(range(16)), max_len=16, bos_id=bos)


def test_lambada_target_is_the_space_prefixed_last_word():
    tok = StubBPE()
    items = [{"context": "She opened the door and saw her old friend", "candidates": [" standing"], "gold": 0}]
    stats: dict = {}
    queries, index = flatten(items, tok, 64, bos_id=128000, stats=stats)
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]  # noqa: E731
    ctx = enc("She opened the door and saw her old friend")
    assert queries[0][0] == [128000] + ctx + enc(" standing") and queries[0][2] == enc(" standing")[0]
    assert queries[0][0][queries[0][1] + 1] == queries[0][2] and index == [[[0]]]
    assert stats == {"n_candidates": 1, "boundary_mismatch": 0}


def test_boundary_mismatch_is_counted():
    tok = StubBPE()  # "xa" + "b" (no space) merges across the boundary in the joint tokenization
    stats: dict = {}
    flatten([{"context": "xa", "candidates": ["b"], "gold": 0},
             {"context": "x a", "candidates": [" b"], "gold": 0}], tok, 16, bos_id=None, stats=stats)
    assert stats == {"n_candidates": 2, "boundary_mismatch": 1}


# -- glp_compare statistics -----------------------------------------------------------------------

def test_frechet_closed_form_and_standardization():
    g = torch.Generator().manual_seed(0)
    d = 5
    mu2 = torch.tensor([1.0, 0, -2, 0.5, 0], dtype=torch.float64)
    s1 = torch.tensor([1.0, 2.0, 0.5, 1.0, 3.0], dtype=torch.float64)
    s2 = torch.tensor([4.0, 1.0, 0.5, 0.25, 3.0], dtype=torch.float64)
    exact = float(mu2.pow(2).sum() + (s1.sqrt() - s2.sqrt()).pow(2).sum())
    x = torch.randn(200_000, d, generator=g, dtype=torch.float64) * s1.sqrt()
    y = mu2 + torch.randn(200_000, d, generator=g, dtype=torch.float64) * s2.sqrt()
    assert abs(glp.frechet(x, y) - exact) < 0.05
    # per-dim standardization by (mean, std) changes the units of the distance, not its zero
    mean, std = x.mean(0), x.std(0)
    xs, ys = glp.standardize(x, mean, std), glp.standardize(y, mean, std)
    assert abs(float(xs.mean(0).abs().max())) < 1e-9 and torch.allclose(xs.std(0), torch.ones(d, dtype=torch.float64))
    assert abs(glp.frechet(xs, ys) - float(((mu2 / s1.sqrt()) ** 2).sum() + ((s1.sqrt() / s1.sqrt()) - (s2.sqrt() / s1.sqrt())).pow(2).sum())) < 0.05
    a, b = torch.randn(4000, 8, generator=g), torch.randn(4000, 8, generator=g)
    assert glp.frechet(a, b) < 0.05 and glp.frechet(a, a) < 1e-8
    # a rank-deficient covariance (N < d, the small-sample case) must not produce NaN / negative distances
    c, e = torch.randn(6, 32, generator=g), torch.randn(6, 32, generator=g)
    assert glp.frechet(c, e) >= 0


def test_recon_stats_conventions():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(500, 16, generator=g, dtype=torch.float64) * 2 + 3
    st = glp.ReconStats(16)
    st.add(x[:200], x[:200]); st.add(x[200:], x[200:])
    r = st.result()
    assert r["fvu"] == pytest.approx(0, abs=1e-12) and r["cosine"] == pytest.approx(1) and r["nmse"] == pytest.approx(0, abs=1e-12)
    # predicting the dataset mean gives FVU = 1 (the SAE convention), NMSE < 1 because the mean is far from 0
    st = glp.ReconStats(16)
    st.add(x, x.mean(0).expand_as(x))
    r = st.result()
    assert r["fvu"] == pytest.approx(1.0, abs=1e-9) and r["explained_variance"] == pytest.approx(0.0, abs=1e-9)
    assert r["nmse"] < 1.0 and r["nmse"] == pytest.approx(float((x - x.mean(0)).pow(2).sum() / x.pow(2).sum()), rel=1e-9)
    # predicting zero: NMSE = 1, FVU = sum||x||² / total variance > 1
    st = glp.ReconStats(16)
    st.add(x, torch.zeros_like(x))
    r = st.result()
    assert r["nmse"] == pytest.approx(1.0) and r["fvu"] > 1.0


def test_participation_ratio_and_latent_descriptors():
    assert glp.participation_ratio(torch.ones(10)) == pytest.approx(10.0)
    assert glp.participation_ratio(torch.tensor([1.0, 0, 0, 0])) == pytest.approx(1.0)
    g = torch.Generator().manual_seed(2)
    N, J, d = 4000, 3, 8
    mu = torch.randn(N, J, d, generator=g)
    mu[..., 4:] *= 0.01                           # dims 4..7 carry no information about x
    logvar = torch.zeros(N, J, d)                 # sigma = 1: KL per dim = 0.5 mu²
    lat = glp.latent_descriptors(mu, logvar)
    assert lat["active_units_block"] == [4, 4, 4] and lat["active_units_total"] == 12
    assert lat["active_units_fraction"] == pytest.approx(0.5)
    assert lat["effective_rank_block"][0] == pytest.approx(4.0, abs=0.3)
    assert 10.5 < lat["effective_rank_joint"] < 12.5  # 3 blocks x 4 independent live dims
    assert lat["floor_dims"] == 12 and lat["floor_dim_fraction"] == pytest.approx(0.5)  # collapsed dims (KL ~ 5e-5)
    fb = glp.latent_descriptors(mu, logvar, free_bits=0.1)
    assert fb["floor_dims"] == 12 and "free_bits" in fb["floor_definition"]


# -- W&B eval group -------------------------------------------------------------------------------

def test_log_eval_wandb_noop_and_group(tmp_path, monkeypatch):
    assert eval_results.log_eval_wandb(None, "x", {"a": 1.0}, out_dir=tmp_path) is None
    assert eval_results.log_eval_wandb("none", "x", {"a": 1.0}, out_dir=tmp_path) is None
    seen = {}

    class FakeLogger:
        url = "http://wandb/run"

        def __init__(self, project, *, run_dir, run_name, config, entity=None, group=None, job_type=None, tags=None):
            seen.update(project=project, name=run_name, group=group, job_type=job_type, config=config)

        def summary(self, data):
            seen["summary"] = data

        def log_media(self, **kw):
            seen["media"] = kw

        def finish(self):
            seen["finished"] = True

    import specdec_af.training.train as train
    monkeypatch.setattr(train, "WandbLogger", FakeLogger)
    url = eval_results.log_eval_wandb("proj", "benchmarks/run1", {"lambada": {"gpt2": {"acc": 0.5}}, "n": 3},
                                      out_dir=tmp_path, config={"k": 1})
    assert url == "http://wandb/run" and seen["group"] == "eval" and seen["job_type"] == "benchmarks" and seen["finished"]
    assert seen["summary"] == {"eval/lambada/gpt2/acc": 0.5, "eval/n": 3}


# -- frozen LM loader -----------------------------------------------------------------------------

def test_load_frozen_lm_dispatch(monkeypatch):
    import specdec_af.data.stream as stream
    calls = []
    if SPEC.name == "gpt2":
        monkeypatch.setattr(stream, "load_frozen_gpt2", lambda name, device: calls.append((name, device)) or "lm")
        assert load_frozen_lm(None, "cpu") == "lm" and calls == [(SPEC.hf_name, "cpu")]
        assert load_frozen_lm({"model": {"name": "x/y"}}, "cpu") == "lm" and calls[-1] == ("x/y", "cpu")
    else:
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(1))
        monkeypatch.setattr(stream, "load_frozen_llama", lambda name, dtype: calls.append((name, dtype)) or Tiny(), raising=False)
        m = load_frozen_lm(None, "cpu", dtype=torch.bfloat16)
        assert calls == [(SPEC.hf_name, torch.bfloat16)] and not m.training and not m.w.requires_grad
