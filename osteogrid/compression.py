# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The standard laboratory test: squeeze a bone sample between two smooth platens."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fem import PeriodicCell


@dataclass(frozen=True)
class Compression:
    """Result per unit strain; stresses scale with the strain and energies with its square."""

    apparent_modulus: float
    volume_fraction: float
    energy_density: np.ndarray  # for a strain of 1, same shape as the image
    iterations: int

    def failure_strain(self, volume: float = 0.02, limit: float = 0.007, modulus: np.ndarray | float = 1.0) -> float:
        """Apparent strain at which ``volume`` of the bone exceeds an effective strain ``limit``.

        This is the Pistoia et al. (2002, doi:10.1016/S8756-3282(02)00736-6) criterion, with
        effective strain sqrt(2 U / E).
        """
        e = np.broadcast_to(modulus, self.energy_density.shape)
        bone = self.energy_density > 0
        eff = np.sqrt(2 * self.energy_density[bone] / e[bone])
        return float(limit / np.quantile(eff, 1 - volume))


def compress(modulus: np.ndarray, axis: int = 2, nu: float = 0.3, tol: float = 1e-6) -> Compression:
    """Uniaxial compression with frictionless platens and free sides.

    Args:
      modulus: Young's modulus of each voxel, 0 for marrow.
      axis: loading direction.
    """
    e = np.moveaxis(np.asarray(modulus, float), axis, 2)
    nx, ny, nz = e.shape
    # A reflected copy makes the platens symmetry planes, which is what frictionless means. A gap
    # of at least one empty voxel separates the sides from their periodic images. Sizes are rounded
    # up so that the multigrid has several levels to work with.
    side = [_round_up(n + 1) for n in (nx, ny)]
    height = _round_up(2 * nz)
    if height != 2 * nz:
        raise ValueError(f"the loading direction must have a multiple of 4 voxels, got {nz}")
    cell_e = np.zeros((*side, height))
    cell_e[:nx, :ny, :nz] = e
    cell_e[:nx, :ny, nz:] = e[:, :, ::-1]
    cell = PeriodicCell(cell_e, nu)
    strain = np.array([0, 0, 1.0, 0, 0, 0])
    # The gap lets the sides move freely, so lateral stress is zero whatever the lateral strain.
    u = cell.solve(strain, tol)
    energy = cell.energy_density(u, strain)[:nx, :ny, :nz]
    return Compression(2 * energy.sum() / e.size, float((e > 0).mean()), np.moveaxis(energy, 2, axis), cell.iterations)


def _round_up(n: int) -> int:
    return -(-n // 8) * 8
