"""has_wandb_login: any W&B-looking ~/.netrc host counts (wandb 0.31 logs in at api.forge.coreweave.com)."""
from __future__ import annotations

import pytest

from specdec_af.utils.wandb_auth import has_wandb_login


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))


def _netrc(tmp_path, host):
    p = tmp_path / ".netrc"
    p.write_text(f"machine {host}\n  login user\n  password {'k' * 40}\n")
    p.chmod(0o600)


def test_no_netrc_no_key():
    assert not has_wandb_login()


@pytest.mark.parametrize("host", ["api.wandb.ai", "api.forge.coreweave.com"])
def test_known_hosts(tmp_path, host):
    _netrc(tmp_path, host)
    assert has_wandb_login()


def test_unrelated_host_ignored_unless_base_url_names_it(tmp_path, monkeypatch):
    _netrc(tmp_path, "github.com")
    assert not has_wandb_login()
    monkeypatch.setenv("WANDB_BASE_URL", "https://github.com")
    assert has_wandb_login()


def test_env_key(monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "x" * 40)
    assert has_wandb_login()
