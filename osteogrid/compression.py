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


def compress(modulus: np.ndarray, axis: int = 2, nu: float = 0.3, tol: float = 1e-6, platens: str = "smooth") -> Compression:
    """Uniaxial compression with free sides.

    Args:
      modulus: Young's modulus of each voxel, 0 for marrow.
      axis: loading direction.
      platens: "smooth" lets both ends slide without friction. "glued" holds them sideways, as end caps do.
        "glued below" holds only the end at index 0, which is how many published voxel models are set up.
    """
    e = np.moveaxis(np.asarray(modulus, float), axis, 2)
    nx, ny, nz = e.shape
    if platens not in ("smooth", "glued", "glued below"):
        raise ValueError(f'platens must be "smooth", "glued" or "glued below", got {platens!r}')
    below, above = _plates(nz, platens)
    height = below + nz + above
    if nz % 2 or height % 4:
        raise ValueError(f"the loading direction needs a multiple of 4 voxels, or of 2 with glued platens, got {nz}")
    # A reflected copy makes the platens symmetry planes, which is what frictionless means. A gap
    # of at least one empty voxel separates the sides from their periodic images. Sizes are rounded
    # up so that the multigrid has several levels to work with. Glued ends stand on a plate of
    # nearly rigid voxels, which moves with the platen but cannot widen.
    half = np.zeros((_round_up(nx + 1), _round_up(ny + 1), height))
    half[:nx, :ny, below : below + nz] = e
    half[:nx, :ny, :below] = half[:nx, :ny, below + nz :] = _RIGID * e.max()
    cell = PeriodicCell(np.concatenate([half, half[:, :, ::-1]], axis=2), nu)
    strain = np.array([0, 0, 1.0, 0, 0, 0])
    # The gap lets the sides move freely, so lateral stress is zero whatever the lateral strain.
    u = cell.solve(strain, tol)
    energy = cell.energy_density(u, strain)[:nx, :ny, :height]
    # All of the shortening happens in the sample. Scale to a strain of 1 in the sample alone.
    energy = energy * (nz / height) ** 2
    apparent = 2 * energy.sum() / e.size
    return Compression(apparent, float((e > 0).mean()), np.moveaxis(energy[:, :, below : below + nz], 2, axis), cell.iterations)


_RIGID = 1e4  # stiffness of a glued plate over that of the stiffest tissue


def _plates(nz: int, platens: str) -> tuple[int, int]:
    """Voxels of plate below and above, at least two each, that bring the height to a multiple of 4."""
    if platens == "smooth":
        return 0, 0
    if platens == "glued below":
        return 2 + (-(nz + 2) % 4), 0
    return 2, 2 + (-nz % 4)


def _round_up(n: int) -> int:
    return -(-n // 8) * 8
