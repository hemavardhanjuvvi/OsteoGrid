# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Load-driven bone remodelling: form where strained, resorb where idle, only at surfaces."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from .fem import PeriodicCell
from .morphology import fabric


@dataclass(frozen=True)
class Mechanostat:
    """Surface velocity against strain energy density, after Frost.

    Below ``(1 - lazy) * setpoint`` bone is removed, above ``(1 + lazy) * setpoint`` it is added,
    and in between nothing happens. Beyond the lazy zone the velocity is linear in the stimulus and
    saturates at one voxel per unit time.

    Args:
      setpoint: strain energy density the tissue is content with, MPa.
      lazy: half-width of the lazy zone as a fraction of the setpoint.
      slope: velocity per relative excess of stimulus.
      reach: distance over which bone cells sense load, in voxels (Gaussian standard deviation).
    """

    setpoint: float = 1.25e-3
    lazy: float = 0.1
    slope: float = 1.0
    reach: float = 1.0

    def velocity(self, stimulus: np.ndarray) -> np.ndarray:
        x = stimulus / self.setpoint - 1
        return np.clip(self.slope * np.where(x > 0, np.maximum(x - self.lazy, 0), np.minimum(x + self.lazy, 0)), -1, 1)


def rotate_stress(stress, axis: str, degrees: float) -> np.ndarray:
    """Voigt stress after turning the load about a coordinate axis (right-hand rule)."""
    s = np.asarray(stress, float)
    m = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    c, d = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    r = {"x": [[1, 0, 0], [0, c, -d], [0, d, c]], "y": [[c, 0, d], [0, 1, 0], [-d, 0, c]], "z": [[c, -d, 0], [d, c, 0], [0, 0, 1]]}[axis]  # fmt: skip
    m = np.asarray(r) @ m @ np.asarray(r).T
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[1, 2], m[0, 2], m[0, 1]])


@dataclass
class Record:
    step: int
    volume_fraction: float
    stiffness: np.ndarray
    fabric_axis: np.ndarray
    anisotropy: float
    iterations: int
    stimulus: float


@dataclass
class Bone:
    """A periodic block of trabecular bone that adapts to its loads.

    Args:
      density: bone fraction of each voxel, 0 to 1.
      loads: list of (macroscopic stress in Voigt order [MPa], relative number of cycles).
      modulus: tissue Young's modulus, MPa.
    """

    density: np.ndarray
    loads: list[tuple[np.ndarray, float]]
    modulus: float = 10_000.0
    nu: float = 0.3
    rule: Mechanostat = field(default_factory=Mechanostat)
    tol: float = 1e-3
    history: list[Record] = field(default_factory=list)
    _fields: list | None = None

    def _modulus_map(self) -> np.ndarray:
        # Thin remnants carry no load; treating them as holes keeps the solver honest.
        return np.where(self.density > 0.05, self.density, 0.0) * self.modulus

    def stimulus(self) -> np.ndarray:
        """Cycle-weighted strain energy density of the bone tissue, as its cells would sense it."""
        cell = PeriodicCell(self._modulus_map(), self.nu)
        c, us = cell.stiffness(self.tol, self._fields)
        self._fields, its = us, cell.iterations
        mutual = cell.mutual_energy(us, np.eye(6))
        energy = np.zeros(self.density.shape)
        total = sum(w for _, w in self.loads)
        for stress, w in self.loads:
            strain = np.linalg.solve(c, np.asarray(stress, float))
            energy += w / total * np.einsum("i,ijxyz,j->xyz", strain, mutual, strain)
        # Energy per voxel, smoothed, over bone per voxel, smoothed: the mean over nearby tissue.
        smooth = lambda f: gaussian_filter(f, self.rule.reach, mode="wrap")  # noqa: E731
        weight = smooth(self.density)
        s = np.divide(smooth(energy), weight, out=np.zeros_like(weight), where=weight > 1e-3)
        values, vectors = fabric(self.density)
        tissue = energy.sum() / self.density.sum()
        self.history.append(Record(len(self.history), float(self.density.mean()), c, vectors[:, 0],
                                   float(1 - values[0] / values[2]), its, float(tissue)))  # fmt: skip
        return s

    def step(self, dt: float = 0.5) -> Record:
        """Move the bone surface by dt x velocity (in voxels)."""
        v = self.rule.velocity(self.stimulus())
        moved = np.clip(self.density + dt * v * _upwind_gradient(self.density, v), 0, 1)
        self.density = sharpen(moved)
        return self.history[-1]


def sharpen(f: np.ndarray, sweeps: int = 4, width: float = 0.5, dt: float = 0.1) -> np.ndarray:
    """Undo the smearing that moving a surface on a grid causes, without changing the bone volume.

    Solves df/dt + div(f (1 - f) n) = width lap(f), after Olsson & Kreiss (2005,
    doi:10.1016/j.jcp.2005.04.007): bone is pushed up its own gradient until the surface is about
    two voxels wide. Fluxes are exchanged between neighbours, so the total is conserved;
    half a voxel is the smallest width for which the scheme stays between 0 and 1.
    """
    g = np.stack([(np.roll(f, -1, a) - np.roll(f, 1, a)) / 2 for a in range(3)])
    n = g / np.maximum(np.sqrt((g**2).sum(0)), 1e-3)  # fades out where there is no surface
    for _ in range(sweeps):
        out = f.copy()
        for a in range(3):
            up = np.roll(f, -1, a)
            mid = 0.5 * (f + up)
            flux = mid * (1 - mid) * 0.5 * (n[a] + np.roll(n[a], -1, a)) - width * (up - f)
            out -= dt * (flux - np.roll(flux, 1, a))
        f = out
    return np.clip(f, 0, 1)


def _upwind_gradient(f: np.ndarray, v: np.ndarray) -> np.ndarray:
    """|grad f| with one-sided differences chosen so that surfaces move without oscillating.

    Zero wherever a voxel and its neighbours are equal, so bone changes only at surfaces.
    """
    grow, shrink = np.zeros_like(f), np.zeros_like(f)
    for ax in range(3):
        for s in (1, -1):
            d = np.roll(f, s, ax) - f
            grow += np.maximum(d, 0) ** 2
            shrink += np.minimum(d, 0) ** 2
    return np.sqrt(np.where(v > 0, grow, shrink))
