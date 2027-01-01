"""Nonperiodic Coulomb and two-body D3(BJ) terms for AIMNet2 wB97M-D3.

The physical constants, cutoffs and interpolation follow AIMNetCentral
(see data/AIMNet2-LICENSE.txt). Distances at the public boundary are Å.
Each internal entry represents an unordered atom pair, counted only once.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

HARTREE = 27.211386024367243  # eV
BOHR = 0.5291772105638411  # Å


class PairEnergy:
    """Precompute the geometry-independent terms for one molecule."""

    def __init__(self, weights: dict, numbers: np.ndarray):
        i, j = self.i, self.j = np.triu_indices(len(numbers), 1)
        cov = weights["rcov"][numbers]
        r4r2 = weights["r4r2"][numbers]
        self.rsum = (cov[i] + cov[j]) * BOHR
        self.rr = 3.0 * r4r2[i] * r4r2[j]
        r0 = 0.566 * np.sqrt(self.rr) + 3.128
        self.r06, self.r08 = r0**6, r0**8
        self.rc = float(weights["outputs.srcoulomb.rc"])
        idx = np.searchsorted(weights["elements"], numbers)
        table = weights["c6ab"][idx[i], idx[j]].reshape(len(i), 25, 3)
        self.ref, self.cn_i, self.cn_j = (np.ascontiguousarray(x) for x in table.transpose(2, 0, 1))
        self.invalid = self.ref == 0
        self.n = len(numbers)

    def _sum_atoms(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.bincount(self.i, left, self.n) + np.bincount(self.j, right, self.n)

    def _dispersion(self, r: np.ndarray):
        # Smooth coordination numbers and their radial derivatives.
        f = expit(16 * (self.rsum / r - 1))
        f[r >= 15] = 0
        df = -16 * f * (1 - f) * self.rsum / r**2
        cn = self._sum_atoms(f, f)
        di = cn[self.i, None] - self.cn_i
        dj = cn[self.j, None] - self.cn_j
        logw = -4 * (di**2 + dj**2)
        logw[self.invalid] = -np.inf
        logw -= logw.max(axis=1, keepdims=True)
        # Same negligible-weight cutoff as the reference kernel.
        w = np.exp(np.where(logw >= -12, logw, -np.inf))
        w /= w.sum(axis=1, keepdims=True)
        c6 = (self.ref * w).sum(axis=1)
        dc = -8 * w * (self.ref - c6[:, None])
        dc_i, dc_j = (dc * di).sum(axis=1), (dc * dj).sum(axis=1)

        # D3(BJ) damping and a quintic 12–15 Å switching window.
        t = np.clip((r - 12.0) / 3.0, 0.0, 1.0)
        switch = 1.0 - t**3 * (10 - 15 * t + 6 * t**2)
        ds = -10 * t**2 * (1 - t) ** 2
        r6, r8 = (r / BOHR) ** 6, (r / BOHR) ** 8
        a, b = 1 / (r6 + self.r06), 1 / (r8 + self.r08)
        s8 = 0.3908 * self.rr
        damp = a + s8 * b
        ddamp = -(6 * r6 * a**2 + 8 * s8 * r8 * b**2) / r
        d_energy_dc = -HARTREE * switch * damp
        e = d_energy_dc @ c6
        de_dr = -HARTREE * c6 * (switch * ddamp + ds * damp)
        de_dcn = self._sum_atoms(d_energy_dc * dc_i, d_energy_dc * dc_j)
        de_dr += (de_dcn[self.i] + de_dcn[self.j]) * df
        return e, de_dr

    def evaluate(self, distances: np.ndarray, q: np.ndarray):
        """Return energy [eV], dE/dq and dE/dr for all unique pairs."""
        r = distances[self.i, self.j]
        e_disp, dr_disp = self._dispersion(r)
        # The network already represents the short-range Coulomb term.
        den = np.maximum(1 - (r / self.rc) ** 2, 1e-6)
        sr = np.exp(1 - 1 / den)
        kernel = HARTREE * BOHR * (1 - sr) / r
        dk = HARTREE * BOHR * 2 * sr / (self.rc * den) ** 2 - kernel / r
        qi, qj = q[self.i], q[self.j]
        dq = self._sum_atoms(kernel * qj, kernel * qi)
        return e_disp + kernel @ (qi * qj), dq, dr_disp + dk * qi * qj
