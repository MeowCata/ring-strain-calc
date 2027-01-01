"""Ideal-gas rigid-rotor harmonic-oscillator (RRHO) enthalpy correction.

Works with analytic gradients of a double-precision molecular potential.
The Hessian is evaluated by central differences, in eV / Å². No empirical
frequency scale factor and no implicit solvent corrections are applied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, c, elementary_charge, hbar

_T = 298.15
_KT = Boltzmann * _T / elementary_charge
_W2 = elementary_charge * 1e20 / atomic_mass


@dataclass(frozen=True)
class ThermalCorrection:
    zpe_ev: float
    vibration_ev: float
    translation_rotation_pv_ev: float
    frequencies_cm1: tuple[float, ...]
    temperature_k: float = _T

    @property
    def total_ev(self):
        return self.zpe_ev + self.vibration_ev + self.translation_rotation_pv_ev


def hessian(potential, positions, step=0.0002):
    """Numerical Cartesian Hessian from 2*(3N) analytic gradient calls."""
    x = positions.ravel()
    h = np.empty((x.size, x.size))
    for k in range(x.size):
        offset = np.zeros_like(x)
        offset[k] = step
        positive = potential.evaluate(x + offset)[1]
        negative = potential.evaluate(x - offset)[1]
        h[:, k] = ((positive - negative) / (2 * step)).ravel()
    return (h + h.T) * 0.5


def modes(xyz: np.ndarray, masses: np.ndarray, hessian_matrix: np.ndarray):
    """Project out rigid translations and rotations before diagonalization."""
    centered = xyz - np.average(xyz, axis=0, weights=masses)
    roots = np.sqrt(masses)[:, None]
    trans = [(np.ones_like(xyz) * axis * roots).ravel() for axis in np.eye(3)]
    rot = [(np.cross(axis, centered) * roots).ravel() for axis in np.eye(3)]
    q, singular, _ = np.linalg.svd(np.column_stack(trans + rot), full_matrices=True)
    external = int(np.sum(singular > 1e-7 * singular[0]))
    if external not in (5, 6):
        raise ValueError("无法确定分子的平动与转动自由度。")
    basis = q[:, external:] / np.repeat(roots, 3)[:, None]
    eigen = np.linalg.eigvalsh(basis.T @ hessian_matrix @ basis)
    omega = np.sign(eigen) * np.sqrt(np.abs(eigen) * _W2)
    return omega, external


def rrho(omega, external):
    """Unscaled harmonic modes. Small numerical imaginary modes use |ω|."""
    wn = omega / (2 * np.pi * c * 100)
    if wn.min() < -25:
        raise ValueError(
            f"最低振动模式为 {wn.min():.1f} cm⁻¹，疑似鞍点，未报告焓。可增大搜索力度或更换种子。"
        )
    quanta = hbar * np.abs(omega) / elementary_charge
    zpe = quanta.sum() / 2
    x = np.maximum(quanta / _KT, 1e-10)
    thermal = _KT * np.sum(x / np.expm1(x))
    # (3 trans + 3 or 2 rot) * kT/2 plus pV = kT.
    ideal = _KT * (1 + external / 2)
    return ThermalCorrection(float(zpe), float(thermal), float(ideal), tuple(map(float, wn)))


def correction(potential, xyz, masses):
    return rrho(*modes(xyz, masses, hessian(potential, xyz)))
