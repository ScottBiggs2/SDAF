"""Credential detection for ``logging.require_wandb`` (no network, no ``import wandb``).

The W&B host is not fixed: wandb 0.31 logs in against ``api.forge.coreweave.com`` while older clients and
self-hosted servers use ``api.wandb.ai``, so the check accepts a ``WANDB_API_KEY`` or a ``~/.netrc`` entry for any
host that looks like W&B (``wandb`` / ``coreweave`` in the name) or for the host in ``WANDB_BASE_URL``.
"""
from __future__ import annotations

import netrc
import os
from urllib.parse import urlparse


def has_wandb_login() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        hosts = netrc.netrc().hosts
    except (OSError, netrc.NetrcParseError):
        return False
    base = urlparse(os.environ.get("WANDB_BASE_URL", "")).hostname or ""
    for host, (_login, _acct, password) in hosts.items():
        if password and (host == base or "wandb" in host or "coreweave" in host):
            return True
    return False
