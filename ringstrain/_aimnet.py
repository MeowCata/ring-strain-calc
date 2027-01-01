"""Small-molecule CPU implementation of AIMNet2 wB97M-D3, member 0.

Specialized to one closed-shell molecule in vacuum. The tensors implement
the dense (no padding) architecture in AIMNetCentral. Analytical reverse
derivatives allow geometry optimization without an autodiff runtime.
Upstream MIT notices are in data/AIMNet2-LICENSE.txt.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from ._physics import PairEnergy

_MODEL = Path(__file__).with_name("data") / "aimnet2.npz"
_ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53)


@lru_cache(maxsize=1)
def _load():
    with np.load(_MODEL, allow_pickle=False) as archive:
        w = {k: v.astype(np.float64, copy=False) for k, v in archive.items()}
    if tuple(w["elements"]) != _ELEMENTS:
        raise ValueError("AIMNet2 模型元素列表与程序不匹配。")
    return w


class _MLP:
    """A fixed dense network with GELU hidden layers."""

    def __init__(self, w, name: str, count: int, last_linear: bool):
        self.layers = [
            (w[f"{name}.{2 * i}.weight"], w[f"{name}.{2 * i}.bias"], last_linear and i == count - 1)
            for i in range(count)
        ]

    def forward(self, x):
        slopes = []
        for weight, bias, linear in self.layers:
            x = x @ weight.T + bias
            if linear:
                slopes.append(None)
            else:
                phi = ndtr(x)
                slopes.append(phi + x * np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi))
                x = x * phi
        return x, slopes

    def backward(self, grad, slopes):
        for (weight, _, _), slope in zip(reversed(self.layers), reversed(slopes), strict=True):
            if slope is not None:
                grad = grad * slope
            grad = grad @ weight
        return grad


def _environment(delta, distances, rc, eta, centers):
    """Build scalar and vector Gaussians and their radial derivatives."""
    u = delta / distances[:, :, None]
    x = np.minimum(distances, rc) * (np.pi / rc)
    cutoff = (1 + np.cos(x)) * 0.5
    dcutoff = (-0.5 * np.pi / rc) * np.sin(x)
    dr = distances[:, :, None] - centers
    gauss = np.exp(-eta * dr**2)
    radial = cutoff[:, :, None] * gauss
    d_radial = gauss * dcutoff[:, :, None] - (2 * eta) * dr * radial
    axes = np.concatenate((np.ones_like(u[:, :, :1]), u), axis=2)
    # For each Gaussian, one matrix multiplication aggregates all neighbors.
    basis = radial[:, :, :, None] * axes[:, :, None, :]
    n = len(distances)
    basis = np.ascontiguousarray(basis.transpose(2, 0, 3, 1)).reshape(16, n * 4, n)
    return basis, (u, radial, d_radial, axes)


def _geometry_backward(state, distances, db):
    u, radial, d_radial, axes = state
    n = len(u)
    db = db.reshape(16, n, 4, n).transpose(1, 3, 0, 2)
    dr = np.einsum("ijgd,ijd,ijg->ij", db, axes, d_radial)
    du = np.einsum("ijgd,ijg->ijd", db[:, :, :, 1:], radial)
    du -= u * np.sum(du * u, axis=2, keepdims=True)
    dx = dr[:, :, None] * u + du / distances[:, :, None]
    return dx.sum(axis=0) - dx.sum(axis=1)


def _convolve(a, q, basis, proj):
    n = len(a)
    h = a
    if q is not None:
        h = np.concatenate((a, np.broadcast_to(q[:, None, None], (n, 1, 16))), axis=1)
    channels = h.shape[1]
    features = np.ascontiguousarray(h.transpose(2, 0, 1))
    raw = (basis @ features).reshape(16, n, 4, channels).transpose(3, 1, 2, 0)
    scalar = raw[:, :, 0].transpose(1, 0, 2)
    v = raw[:, :, 1:].reshape(channels, n * 3, 16) @ proj[:channels]
    vec = np.sum(v.reshape(channels, n, 3, 12) ** 2, axis=2).transpose(1, 0, 2)
    items = [a.reshape(n, -1), scalar[:, :16].reshape(n, -1), vec[:, :16].reshape(n, -1)]
    if q is not None:
        items.extend((q[:, None], scalar[:, 16], vec[:, 16]))
    return np.concatenate(items, axis=1), (features, v)


def _convolve_backward(state, grad, basis, proj):
    features, v = state
    channels, n = v.shape[0], len(grad)
    gs = grad[:, 256:512].reshape(n, 16, 16)
    gv = grad[:, 512:704].reshape(n, 16, 12)
    if channels == 17:
        gs = np.concatenate((gs, grad[:, None, 705:721]), axis=1)
        gv = np.concatenate((gv, grad[:, None, 721:733]), axis=1)
    dv = 2 * v.reshape(channels, n, 3, 12) * gv.transpose(1, 0, 2)[:, :, None, :]
    dr = dv.reshape(channels, n * 3, 12) @ proj[:channels].transpose(0, 2, 1)
    dg = np.empty((16, n, 4, channels))
    dg[:, :, 0] = gs.transpose(2, 0, 1)
    dg[:, :, 1:] = dr.reshape(channels, n, 3, 16).transpose(3, 1, 2, 0)
    dg = dg.reshape(16, n * 4, channels)
    adj = (basis.transpose(0, 2, 1) @ dg).transpose(1, 2, 0)
    da = adj[:, :16, :] + grad[:, :256].reshape(n, 16, 16)
    dq = adj[:, 16, :].sum(axis=1) + grad[:, 704] if channels == 17 else None
    return da, dq, dg @ features.transpose(0, 2, 1)


class Potential:
    """A molecule-specific potential. Input Å, output eV and eV/Å."""

    def __init__(self, numbers, charge: int = 0):
        z = np.asarray(numbers, dtype=int)
        if len(z) < 2 or not set(z).issubset(_ELEMENTS):
            raise ValueError("原子数不足或含 AIMNet2 未覆盖的元素。")
        w = _load()
        self.n = len(z)
        self.charge = charge
        self.initial = w["afv.weight"][z].reshape(self.n, 16, 16)
        self.shift = w["outputs.atomic_shift.shifts.weight"][z].sum()
        self.proj = np.concatenate((w["conv_a.agh"], w["conv_q.agh"]))
        self.aev = (float(w["aev.rc_s"]), float(w["aev.eta_s"]), w["aev.shifts_s"])
        self.blocks = [_MLP(w, f"mlps.{i}", count, i == 0) for i, count in enumerate((3, 3, 4))]
        self.head = _MLP(w, "outputs.energy_mlp.mlp", 3, True)
        self.pairs = PairEnergy(w, z)

    def evaluate(self, xyz: np.ndarray):
        """Return total energy, positive energy gradient and atomic charges."""
        pos = np.asarray(xyz, dtype=float).reshape(self.n, 3)
        delta = pos[None, :, :] - pos[:, None, :]
        distances = np.linalg.norm(delta, axis=2)
        # Exclude the diagonal from both the feature sum and its derivative.
        np.fill_diagonal(distances, 20.0)
        if not np.isfinite(distances).all() or distances.min() < 0.15:
            raise ValueError("构象出现原子重叠或非有限坐标。")
        basis, geometry = _environment(delta, distances, *self.aev)
        a, q = self.initial, None
        passes = []
        for step, layer in enumerate(self.blocks):
            inputs, conv = _convolve(a, q, basis, self.proj)
            out, mlp = layer.forward(inputs)
            if step == 2:
                break
            raw_q = out[:, 0] if q is None else q + out[:, 0]
            f = out[:, 1]
            norm = np.dot(f, f) + 1e-6
            correction = (self.charge - raw_q.sum()) / norm
            q = raw_q + correction * f**2
            a = a + out[:, 2:].reshape(a.shape)
            passes.append((layer, conv, mlp, f, norm, correction))
        atomic, head = self.head.forward(out)
        e_lr, dq_lr, dr_lr = self.pairs.evaluate(distances, q)
        energy = atomic.sum() + self.shift + e_lr
        d_out = self.head.backward(np.ones_like(atomic), head)
        da, dq, db = _convolve_backward(conv, layer.backward(d_out, mlp), basis, self.proj)
        dq += dq_lr
        for layer, conv, mlp, f, norm, correction in reversed(passes):
            # Backpropagate the charge constraint, then the residual update.
            dq_raw = dq - np.dot(dq, f**2) / norm
            df = 2 * correction * f * dq_raw
            d_out = np.column_stack((dq_raw, df, da.reshape(self.n, -1)))
            dx = layer.backward(d_out, mlp)
            da_new, dq_new, db_new = _convolve_backward(conv, dx, basis, self.proj)
            da += da_new
            if dq_new is not None:
                dq = dq_raw + dq_new
            db += db_new
        grad = _geometry_backward(geometry, distances, db)
        i, j = self.pairs.i, self.pairs.j
        dx_lr = (dr_lr / distances[i, j])[:, None] * delta[i, j]
        np.add.at(grad, i, -dx_lr)
        np.add.at(grad, j, dx_lr)
        return float(energy), grad, q
