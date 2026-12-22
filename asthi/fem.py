# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Matrix-free linear elasticity on a periodic voxel grid.

Every voxel is an 8-node brick with its own Young's modulus and a common Poisson's ratio. All
bricks are the same shape, so one 24 x 24 matrix serves the whole image and no global matrix is
stored. Conjugate gradients are preconditioned with a geometric multigrid V-cycle.

Arrays are indexed [x, y, z]; displacement fields have shape (nx, ny, nz, 3). Voigt order is
xx, yy, zz, yz, xz, xy with engineering shear strains.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numba as nb
import numpy as np

# Node offsets of a brick, in the order used by the element matrices.
NODES = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def isotropic(nu: float) -> np.ndarray:
    """6 x 6 stiffness for a Young's modulus of 1."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[range(3), range(3)] += 2 * mu
    c[range(3, 6), range(3, 6)] = mu
    return c


def _strain_matrix(p: np.ndarray) -> np.ndarray:
    """B (6 x 24) of the unit brick at local point p in [0, 1]^3."""
    b = np.zeros((6, 24))
    for a, n in enumerate(NODES):
        f = np.where(n, p, 1 - p)
        s = 2 * n - 1
        dx, dy, dz = s[0] * f[1] * f[2], f[0] * s[1] * f[2], f[0] * f[1] * s[2]
        b[0, 3 * a], b[1, 3 * a + 1], b[2, 3 * a + 2] = dx, dy, dz
        b[3, 3 * a + 1], b[3, 3 * a + 2] = dz, dy
        b[4, 3 * a], b[4, 3 * a + 2] = dz, dx
        b[5, 3 * a], b[5, 3 * a + 1] = dy, dx
    return b


def element_matrices(nu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stiffness Ke, load per unit macroscopic strain Fe, and centre strain matrix, for E = 1, h = 1."""
    c = isotropic(nu)
    g = 0.5 + np.array([-1, 1]) / (2 * np.sqrt(3))
    ke, fe = np.zeros((24, 24)), np.zeros((24, 6))
    for x in g:
        for y in g:
            for z in g:
                b = _strain_matrix(np.array([x, y, z]))
                ke += b.T @ c @ b / 8
                fe += b.T @ c / 8
    return ke, fe, _strain_matrix(np.full(3, 0.5))


@nb.njit(parallel=True, fastmath=True, cache=True)
def _apply(e, ke, u, out):
    """out = K u. Odd and even x-slabs are swept separately so threads never share a node."""
    nx, ny, nz = e.shape
    out[:] = 0
    for colour in range(2):
        for ii in nb.prange(nx // 2):
            i = 2 * ii + colour
            i1 = i + 1 if i + 1 < nx else 0
            ue = np.empty(24)
            fe = np.empty(24)
            for j in range(ny):
                j1 = j + 1 if j + 1 < ny else 0
                for k in range(nz):
                    ee = e[i, j, k]
                    if ee == 0:
                        continue
                    k1 = k + 1 if k + 1 < nz else 0
                    for c in range(3):
                        ue[c] = u[i, j, k, c]
                        ue[3 + c] = u[i, j, k1, c]
                        ue[6 + c] = u[i, j1, k, c]
                        ue[9 + c] = u[i, j1, k1, c]
                        ue[12 + c] = u[i1, j, k, c]
                        ue[15 + c] = u[i1, j, k1, c]
                        ue[18 + c] = u[i1, j1, k, c]
                        ue[21 + c] = u[i1, j1, k1, c]
                    fe[:] = 0
                    for b in range(24):
                        s = ee * ue[b]
                        for a in range(24):
                            fe[a] += ke[b, a] * s
                    for c in range(3):
                        out[i, j, k, c] += fe[c]
                        out[i, j, k1, c] += fe[3 + c]
                        out[i, j1, k, c] += fe[6 + c]
                        out[i, j1, k1, c] += fe[9 + c]
                        out[i1, j, k, c] += fe[12 + c]
                        out[i1, j, k1, c] += fe[15 + c]
                        out[i1, j1, k, c] += fe[18 + c]
                        out[i1, j1, k1, c] += fe[21 + c]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _apply_coarse(km, u, out):
    """out = K u where each brick has its own matrix. Empty bricks have a zero first entry."""
    nx, ny, nz = km.shape[:3]
    out[:] = 0
    for colour in range(2):
        for ii in nb.prange(nx // 2):
            i = 2 * ii + colour
            ue = np.empty(24, np.float64)
            for j in range(ny):
                for k in range(nz):
                    m = km[i, j, k]
                    if m[0, 0] == 0:
                        continue
                    for a in range(8):
                        x, y, z = (i + (a >> 2)) % nx, (j + ((a >> 1) & 1)) % ny, (k + (a & 1)) % nz
                        for c in range(3):
                            ue[3 * a + c] = u[x, y, z, c]
                    for a in range(8):
                        x, y, z = (i + (a >> 2)) % nx, (j + ((a >> 1) & 1)) % ny, (k + (a & 1)) % nz
                        for c in range(3):
                            s = 0.0
                            for b in range(24):
                                s += m[3 * a + c, b] * ue[b]
                            out[x, y, z, c] += s


def _child_interpolation() -> np.ndarray:
    """P[c] (24 x 24) maps the corner displacements of a brick to those of its c-th eighth."""
    p = np.zeros((8, 24, 24))
    for c, off in enumerate(NODES):
        for a, n in enumerate(NODES):
            x = (off + n) / 2
            for b, m in enumerate(NODES):
                w = np.prod(np.where(m, x, 1 - x))
                p[c, 3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = w * np.eye(3)
    return p


@nb.njit(parallel=True, fastmath=True, cache=True)
def _galerkin_first(e, m, out):
    """Coarse matrices of a grid with one shared element matrix: a weighted sum of eight."""
    nx, ny, nz = out.shape[:3]
    for i in nb.prange(nx):
        for j in range(ny):
            for k in range(nz):
                out[i, j, k] = 0
                for c in range(8):
                    w = e[2 * i + (c >> 2), 2 * j + ((c >> 1) & 1), 2 * k + (c & 1)]
                    if w > 0:
                        for a in range(24):
                            for b in range(24):
                                out[i, j, k, a, b] += w * m[c, a, b]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _galerkin_next(fine, p, out):
    nx, ny, nz = out.shape[:3]
    for i in nb.prange(nx):
        tmp = np.empty((24, 24))
        for j in range(ny):
            for k in range(nz):
                acc = np.zeros((24, 24))
                for c in range(8):
                    f = fine[2 * i + (c >> 2), 2 * j + ((c >> 1) & 1), 2 * k + (c & 1)]
                    if f[0, 0] == 0:
                        continue
                    pc = p[c]
                    tmp[:] = 0
                    for a in range(24):
                        for d in range(24):
                            if pc[d, a] != 0:
                                for b in range(24):
                                    tmp[a, b] += pc[d, a] * f[d, b]
                    for d in range(24):
                        for b in range(24):
                            if pc[d, b] != 0:
                                for a in range(24):
                                    acc[a, b] += tmp[a, d] * pc[d, b]
                out[i, j, k] = acc


def _scatter(e: np.ndarray, fe: np.ndarray) -> np.ndarray:
    """Assemble a nodal field from one element vector scaled by e."""
    out = np.zeros((*e.shape, 3))
    for a, n in enumerate(NODES):
        w = np.roll(e, tuple(n), (0, 1, 2))
        out += w[..., None] * fe[3 * a : 3 * a + 3]
    return out


@nb.njit(parallel=True, fastmath=True, cache=True)
def _restrict(f, out):
    """Transpose of trilinear interpolation, on a periodic grid."""
    nx, ny, nz = f.shape[:3]
    w = (0.5, 1.0, 0.5)
    for i in nb.prange(nx // 2):
        for j in range(ny // 2):
            for k in range(nz // 2):
                for c in range(3):
                    s = 0.0
                    for a in range(3):
                        for b in range(3):
                            for d in range(3):
                                s += w[a] * w[b] * w[d] * f[(2 * i + a - 1) % nx, (2 * j + b - 1) % ny, (2 * k + d - 1) % nz, c]  # fmt: skip
                    out[i, j, k, c] = s


@nb.njit(parallel=True, fastmath=True, cache=True)
def _prolong_add(c_, u):
    nx, ny, nz = u.shape[:3]
    mx, my, mz = nx // 2, ny // 2, nz // 2
    for i in nb.prange(nx):
        i0, i1 = i // 2, ((i + 1) // 2) % mx
        for j in range(ny):
            j0, j1 = j // 2, ((j + 1) // 2) % my
            for k in range(nz):
                k0, k1 = k // 2, ((k + 1) // 2) % mz
                for c in range(3):
                    u[i, j, k, c] += 0.125 * (
                        c_[i0, j0, k0, c] + c_[i0, j0, k1, c] + c_[i0, j1, k0, c] + c_[i0, j1, k1, c]
                        + c_[i1, j0, k0, c] + c_[i1, j0, k1, c] + c_[i1, j1, k0, c] + c_[i1, j1, k1, c])  # fmt: skip


@nb.njit(parallel=True, fastmath=True, cache=True)
def _dot(a, b):
    s = 0.0
    x, y = a.ravel(), b.ravel()
    for i in nb.prange(x.size):
        s += x[i] * y[i]
    return s


@nb.njit(parallel=True, fastmath=True, cache=True)
def _axpy(alpha, x, y):
    a, b = x.ravel(), y.ravel()
    for i in nb.prange(a.size):
        b[i] += alpha * a[i]


@dataclass
class _Level:
    shape: tuple
    apply: Callable  # apply(u, out) sets out = K u
    inv_diag: np.ndarray
    r: np.ndarray = field(repr=False)
    t: np.ndarray = field(repr=False)
    smooth: int = 2

    def jacobi(self, b, u, steps, from_zero=False):
        """Damped Jacobi. The same number of sweeps before and after keeps the V-cycle symmetric."""
        for s in range(steps):
            if s == 0 and from_zero:
                u[:] = 0.5 * self.inv_diag * b
                continue
            self.apply(u, self.t)
            u += 0.5 * self.inv_diag * (b - self.t)




class PeriodicCell:
    """An image that repeats in all directions, ready to be strained.

    Args:
      modulus: Young's modulus of each voxel. Zero is a true hole, not a soft filler.
      nu: Poisson's ratio of the solid.
    """

    def __init__(self, modulus: np.ndarray, nu: float = 0.3):
        e = np.ascontiguousarray(modulus, float)
        if e.ndim != 3 or any(n % 2 for n in e.shape):
            raise ValueError(f"need a 3-D image with even sides, got {e.shape}")
        if (e < 0).any() or not e.any():
            raise ValueError("moduli must be non-negative and not all zero")
        self.shape, self.nu = e.shape, nu
        self.scale = e.max()  # solve in units of the stiffest voxel
        self.ke, self.fe, self.b0 = element_matrices(nu)
        self.e = e / self.scale
        # Bound to the arrays, not to self: a reference cycle would keep every old cell in memory.
        self.levels = [self._level(self.shape, _scatter(self.e, np.diag(self.ke).copy()),
                                   lambda u, out, e=self.e, ke=self.ke: _apply(e, ke, u, out))]  # fmt: skip
        self._coarsen()
        self.iterations = 0

    def _coarsen(self) -> None:
        """Galerkin coarse operators: K_coarse = P' K P, kept as one 24 x 24 matrix per brick.

        Averaging the moduli instead would let thin struts look like a stiff continuum, and the
        coarse grids would stop helping.
        """
        p, shape, km = _child_interpolation(), self.shape, None
        while all(n % 4 == 0 and n > 4 for n in shape):
            shape = tuple(n // 2 for n in shape)
            out = np.empty((*shape, 24, 24), np.float32)
            if km is None:
                _galerkin_first(self.e, np.einsum("cda,de,ceb->cab", p, self.ke, p), out)
            else:
                _galerkin_next(km, p, out)
            km = out
            diag = np.zeros((*shape, 3))
            d = np.einsum("...aa->...a", km).astype(float)
            for a, n in enumerate(NODES):
                diag += np.roll(d[..., 3 * a : 3 * a + 3], tuple(n), (0, 1, 2))
            self.levels.append(self._level(shape, diag, lambda u, out, m=km: _apply_coarse(m, u, out)))
        self.levels[-1].smooth = 40

    @staticmethod
    def _level(shape, d, apply) -> _Level:
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 1e-14 * d.max())
        z = np.zeros((*shape, 3))
        return _Level(shape, apply, inv, z, z.copy())

    def _vcycle(self, k: int, b: np.ndarray, u: np.ndarray) -> None:
        lv = self.levels[k]
        lv.jacobi(b, u, lv.smooth, from_zero=True)
        if k + 1 == len(self.levels):
            return
        lv.apply(u, lv.t)
        lv.r[:] = b - lv.t
        nxt = self.levels[k + 1]
        rc, uc = np.empty((*nxt.shape, 3)), np.empty((*nxt.shape, 3))
        _restrict(lv.r, rc)
        self._vcycle(k + 1, rc, uc)
        _prolong_add(uc, u)
        lv.jacobi(b, u, lv.smooth)

    def solve(self, strain, tol: float = 1e-6, u0: np.ndarray | None = None, max_iter: int = 2000) -> np.ndarray:
        """Periodic displacement fluctuation caused by a uniform macroscopic strain (Voigt)."""
        top = self.levels[0]
        b = -_scatter(self.e, self.fe @ np.asarray(strain, float))
        u = np.zeros_like(b) if u0 is None else u0.copy()
        r, z, q = b.copy(), np.empty_like(b), np.empty_like(b)
        if u0 is not None:
            top.apply(u, q)
            r -= q
        norm = np.sqrt(_dot(b, b))
        self.iterations = 0
        if norm < 1e-13 * np.abs(self.fe @ np.asarray(strain, float)).max() * np.sqrt(b.size):
            return u * 0  # uniform material: no fluctuation
        self._vcycle(0, r, z)
        p, rz = z.copy(), _dot(r, z)
        while np.sqrt(_dot(r, r)) > tol * norm:
            if self.iterations >= max_iter:
                raise RuntimeError(f"no convergence in {max_iter} iterations")
            self.iterations += 1
            top.apply(p, q)
            alpha = rz / _dot(p, q)
            _axpy(alpha, p, u)
            _axpy(-alpha, q, r)
            self._vcycle(0, r, z)
            new = _dot(r, z)
            p *= new / rz
            p += z
            rz = new
        return u

    def _element_displacement(self, u):
        return np.concatenate([np.roll(u, tuple(-n), (0, 1, 2)) for n in NODES], axis=-1)

    def strain(self, u: np.ndarray, strain) -> np.ndarray:
        """Strain at every voxel centre, shape (nx, ny, nz, 6)."""
        return self._element_displacement(u) @ self.b0.T + np.asarray(strain, float)

    def energy_density(self, u: np.ndarray, strain) -> np.ndarray:
        """Strain energy per unit volume, averaged over each voxel."""
        return self.mutual_energy([u], [strain])[0, 0]

    def mutual_energy(self, us, strains) -> np.ndarray:
        """Voxel averages of eps_i : C : eps_j / 2, for combining load cases afterwards."""
        # A macroscopic strain is a linear displacement of the element's nodes.
        ue = []
        for u, s in zip(us, strains):
            sx = np.asarray(s, float)
            g = np.array([[sx[0], sx[5] / 2, sx[4] / 2], [sx[5] / 2, sx[1], sx[3] / 2], [sx[4] / 2, sx[3] / 2, sx[2]]])
            ue.append(self._element_displacement(u) + (NODES @ g).ravel())
        n = len(ue)
        out = np.empty((n, n, *self.shape))
        for i in range(n):
            f = ue[i] @ self.ke
            for j in range(i, n):
                out[i, j] = out[j, i] = 0.5 * self.scale * self.e * np.einsum("...a,...a", f, ue[j])
        return out

    def stiffness(self, tol: float = 1e-6, guesses=None) -> tuple[np.ndarray, list[np.ndarray]]:
        """Apparent 6 x 6 stiffness of the cell and the six fluctuation fields behind it."""
        eye = np.eye(6)
        us = [self.solve(eye[i], tol, None if guesses is None else guesses[i]) for i in range(6)]
        c = 2 * self.mutual_energy(us, eye).mean(axis=(2, 3, 4))
        return c, us
