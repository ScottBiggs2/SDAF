"""Every push-2 script (``scripts/concepts/x*.py``) end to end in --smoke mode on the tiny GPT-2 test DiT (CPU).

The push-2 code is family-agnostic (LM tap, SDE edits, Gaussian nulls), so the GPT-2 fixtures exercise all of
its plumbing; the numbers are meaningless. Positions are kept inside the tiny DiT's window (W = 32).
"""
from __future__ import annotations

import importlib.util
import json
import sys

import numpy as np
import pytest

from specdec_af.concepts import patterns as pt
from specdec_af.concepts.system import MONTHS, POLYSEMOUS, WEEKDAYS
from specdec_af.models.family import SPEC

pytestmark = pytest.mark.skipif(SPEC.name != "gpt2", reason="uses the GPT-2 tiny-DiT fixtures")
T0 = 20


def _run(name, argv, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, f"scripts/concepts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", [name, *argv])
    assert mod.main() == 0


@pytest.fixture(scope="module")
def root(tmp_path_factory, tiny_ldm, gpt2_tokenizer):
    r = tmp_path_factory.mktemp("push2")
    tdir = r / "tokens"
    tdir.mkdir()
    cell = pt.single_token_ids(gpt2_tokenizer, WEEKDAYS + MONTHS + [" he", " she", " one", " two"])
    poly = []
    for w in POLYSEMOUS[:2]:
        try:
            poly.append(pt.single_token_ids(gpt2_tokenizer, [w])[0])
        except ValueError:
            pass
    prev = pt.single_token_ids(gpt2_tokenizer, [" the", " a"])
    for split, seed in (("train", 0), ("val", 1)):
        rng = np.random.default_rng(seed)
        n = 400
        a = rng.integers(1000, 40000, size=(n, 256)).astype(np.uint16)
        allc = cell + poly
        for k in range(n):
            tid = allc[k % len(allc)]
            a[k, T0 + (k // len(allc)) % 3 - 1] = tid
            a[k, T0 + (k // len(allc)) % 3 - 2] = prev[k % 2]
        np.save(tdir / f"{split}.npy", a.reshape(-1))
    return {"root": r, "tokens": tdir, "ckpt": str(tiny_ldm["checkpoint"])}


def _common(r):
    return ["--smoke", "--ldm-checkpoint", r["ckpt"], "--out", str(r["root"]), "--tokens-dir", str(r["tokens"])]


def test_x0(root, monkeypatch):
    _run("x0_gates", [*_common(root), "--p-min", "8", "--p-max", "30", "--tokens", " Monday"], monkeypatch)
    m = json.loads((root["root"] / "x0_smoke" / "metrics.json").read_text())
    assert set(m["a"]["spread_over_var"]) == {"null", "0", "1", "2", "4", "16", "-1"}
    assert m["sampler"] == "g*-ancestral"


def test_x1(root, monkeypatch):
    _run("x1_counterfactual", [*_common(root), "--p-min", "8", "--p-max", "30", "--blocks", "1", "4"], monkeypatch)
    m = json.loads((root["root"] / "x1_smoke" / "metrics.json").read_text())
    blk = m["families"]["weekday"]["blocks"]["1"]["methods"]
    for k in ("vae_p", "vae_q", "sdedit_m0_t0.3", "pairsde_m0", "gdm_a1", "ddm_a1", "rdm_a1"):
        assert k in blk and np.isfinite(blk[k]["kl_mean"])


def test_x2(root, monkeypatch):
    _run("x2_diffmeans", [*_common(root), "--T0", str(T0), "--band", "2"], monkeypatch)
    m = json.loads((root["root"] / "x2_smoke" / "metrics.json").read_text())
    f = m["families"]["weekday"]
    assert len(f["rho"]["gen_ge1"][0]) == 2 and len(f["rho_pair_sde_block"]) > 0


@pytest.mark.parametrize("study", ["d1", "d2", "d3"])
def test_x3(root, monkeypatch, study):
    _run("x3_discovery", [*_common(root), "--study", study, "--T0", str(T0), "--band", "2"], monkeypatch)
    m = json.loads((root["root"] / f"x3_{study}_smoke" / "metrics.json").read_text())
    assert "gen_ge1" in m["readouts"] and len(m["t"]) >= 4
    if study == "d3":
        assert "circles" in m


def test_x4(root, monkeypatch):
    _run("x4_identities", ["--smoke", "--ldm-checkpoint", root["ckpt"], "--out", str(root["root"]), "--T0", str(T0)],
         monkeypatch)
    m = json.loads((root["root"] / "x4_smoke" / "metrics.json").read_text())
    assert len(m["markov"]) == 2 and len(m["kt_two_ways"]["t"]) == 3
