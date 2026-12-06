"""Class-conditional Gaussian nulls in high dimension (push 2: d = 16 × 512 = 8192), eigenbasis form.

Push 1's per-cell Cholesky per (cell, t) in float64 on CPU (``e8_divergence.full_null_kl``) is fine at d = 1784
and too slow at 8192. Here each cell's Ledoit–Wolf covariance Σ_i = U_i Λ_i U_iᵀ is eigendecomposed **once**
(on the GPU when available), and the t-independent diagonals A_ij = diag(U_jᵀ Σ_i U_j) = (U_jᵀ U_i)² λ_i (one d³ product
per ordered pair) are cached per pair. ``dtype`` sets the eigendecomposition / product precision: float32 is ~50×
faster on GPUs with weak fp64 (RTX Pro 6000); Ledoit–Wolf is always float64 and the KL sums accumulate in float64.
The noised law of cell i at t is N((1 − t)μ_i, (1 − t)²Σ_i + t²I), so

    KL_t(i ‖ j) = ½ [ Σ_k ((1 − t)² A_ij,k + t²) / λ_jk(t) + (1 − t)² Σ_k (U_jᵀ(μ_i − μ_j))_k² / λ_jk(t)
                     − d + Σ_k log λ_jk(t) − Σ_k log λ_ik(t) ],   λ_jk(t) = (1 − t)² λ_jk + t².

The null's velocity (for the contrast-field linearity readout, X2) is closed form as well:
E[z | x_t = x] = μ + (1 − t) U diag(λ / λ(t)) Uᵀ (x − (1 − t) μ), v = (x − E[z | x]) / t.
"""
from __future__ import annotations

import torch
from torch import Tensor

from specdec_af.concepts.gauss import ledoit_wolf


class EigenNull:
    """Per-cell Ledoit–Wolf Gaussians, eigendecomposed once. ``cells[i] [n_i, d]`` (rows of real Ψ, flattened)."""

    def __init__(self, cells: list[Tensor], *, device=None, dtype=torch.float64) -> None:
        dev = device or (cells[0].device if cells[0].is_cuda else torch.device("cpu"))
        self.mu, self.lam, self.U = [], [], []
        for c in cells:
            m, cov = ledoit_wolf(c.to(dev, torch.float64))
            w, v = torch.linalg.eigh(cov.to(dtype))
            del cov
            self.mu.append(m.to(dtype))
            self.lam.append(w.clamp_min(1e-10))
            self.U.append(v)
        self.C, self.d = len(cells), int(cells[0].shape[1])
        self.dev, self.dtype = dev, dtype
        self._A: dict[tuple[int, int], Tensor] = {}
        self._P: dict[tuple[int, int], Tensor] = {}

    def _pair(self, i: int, j: int) -> tuple[Tensor, Tensor]:
        if (i, j) not in self._A:
            Uj = self.U[j]
            M = Uj.T @ self.U[i]                                               # U_jᵀ U_i
            self._A[(i, j)] = (M.pow(2) @ self.lam[i]).double()                # diag(U_jᵀ Σ_i U_j)
            del M
            self._P[(i, j)] = (Uj.T @ (self.mu[i] - self.mu[j])).double().pow(2)
        return self._A[(i, j)], self._P[(i, j)]

    @torch.no_grad()
    def kl(self, ts) -> Tensor:
        """``[n_t, C, C]`` KL(cell i at t ‖ cell j at t), float64 on CPU."""
        out = torch.zeros(len(ts), self.C, self.C, dtype=torch.float64)
        for i in range(self.C):
            for j in range(self.C):
                if i == j:
                    continue
                A, P = self._pair(i, j)
                lam_i, lam_j = self.lam[i].double(), self.lam[j].double()
                for k, t in enumerate(ts):
                    t = float(t)
                    lj = (1 - t) ** 2 * lam_j + t ** 2
                    li = (1 - t) ** 2 * lam_i + t ** 2
                    val = 0.5 * ((((1 - t) ** 2 * A + t ** 2) / lj).sum() + (1 - t) ** 2 * (P / lj).sum()
                                 - self.d + lj.log().sum() - li.log().sum())
                    out[k, i, j] = float(val)
            self._A = {k: v for k, v in self._A.items() if k[0] != i}          # free cached pairs of row i
            self._P = {k: v for k, v in self._P.items() if k[0] != i}
        return out

    @torch.no_grad()
    def velocity(self, i: int, x: Tensor, t: float) -> Tensor:
        """Exact velocity of cell i's Gaussian at ``x [B, d]``, level t."""
        x = x.to(self.dev, self.dtype)
        mu, lam, U = self.mu[i], self.lam[i], self.U[i]
        gain = lam / ((1 - t) ** 2 * lam + t ** 2)
        post = mu + (1 - t) * ((x - (1 - t) * mu) @ U * gain) @ U.T
        return (x - post) / t
