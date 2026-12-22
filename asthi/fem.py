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
from dataclasses import dataclass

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
            ue = np.empty(24, u.dtype)
            fe = np.empty(24, u.dtype)
            for j in range(ny):
                j1 = j + 1 if j + 1 < ny else 0
                for k in range(nz):
                    if e[i, j, k] == 0:
                        continue
                    ee = ue.dtype.type(e[i, j, k])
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
            ue = np.empty(24, u.dtype)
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


@nb.njit(parallel=True, fastmath=True, cache=True)
def _apply_first(e, pkp, u, out):
    """out = P' K P u on the first coarse grid, straight from the voxels.

    ``pkp[a]`` is what child voxel ``a`` adds to its parent brick at unit modulus, so nothing has to
    be stored per brick. A solid brick uses the sum of the eight.
    """
    nx, ny, nz = out.shape[:3]
    solid = pkp.sum(axis=0)
    out[:] = 0
    for colour in range(2):
        for ii in nb.prange(nx // 2):
            i = 2 * ii + colour
            ue, fe, w = np.empty(24, u.dtype), np.empty(24, u.dtype), np.empty(8, u.dtype)
            for j in range(ny):
                for k in range(nz):
                    lo, hi = np.inf, 0.0
                    for a in range(8):
                        v = e[2 * i + (a >> 2), 2 * j + ((a >> 1) & 1), 2 * k + (a & 1)]
                        w[a] = v
                        lo, hi = min(lo, v), max(hi, v)
                    if hi == 0:
                        continue
                    for a in range(8):
                        x, y, z = (i + (a >> 2)) % nx, (j + ((a >> 1) & 1)) % ny, (k + (a & 1)) % nz
                        for c in range(3):
                            ue[3 * a + c] = u[x, y, z, c]
                    fe[:] = 0
                    if lo == hi:
                        for b in range(24):
                            t = w[0] * ue[b]
                            for r in range(24):
                                fe[r] += solid[b, r] * t
                    else:
                        for a in range(8):
                            if w[a] == 0:
                                continue
                            for b in range(24):
                                t = w[a] * ue[b]
                                for r in range(24):
                                    fe[r] += pkp[a, b, r] * t
                    for a in range(8):
                        x, y, z = (i + (a >> 2)) % nx, (j + ((a >> 1) & 1)) % ny, (k + (a & 1)) % nz
                        for c in range(3):
                            out[x, y, z, c] += fe[3 * a + c]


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


def _sum_corners(c: np.ndarray) -> np.ndarray:
    """Add per-brick corner values, shape (nx, ny, nz, 24), into a nodal field."""
    return sum(np.roll(c[..., 3 * a : 3 * a + 3].astype(float), tuple(n), (0, 1, 2)) for a, n in enumerate(NODES))


def _can_halve(shape) -> bool:
    return all(n % 4 == 0 and n > 4 for n in shape)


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


@nb.njit(parallel=True, fastmath=True, cache=True)
def _smooth(b, ku, inv, d, u, keep, go):
    """d = keep d + go D^-1 (b - K u), then u += d."""
    nx, ny, nz, nc = u.shape
    for i in nb.prange(nx):
        for j in range(ny):
            for k in range(nz):
                for c in range(nc):
                    d[i, j, k, c] = keep * d[i, j, k, c] + go * inv[i, j, k, c] * (b[i, j, k, c] - ku[i, j, k, c])
                    u[i, j, k, c] += d[i, j, k, c]


@dataclass
class _Level:
    """One grid of the preconditioner, in single precision."""

    shape: tuple
    apply: Callable  # apply(u, out) sets out = K u
    inv_diag: np.ndarray
    degree: int = 3
    span: float = 15.0  # smooth the part of the spectrum within this factor of the top
    top: float = 0.0  # largest eigenvalue of D^-1 K
    inverse: np.ndarray | None = None  # of the coarsest grid, when it is small enough

    def __post_init__(self):
        self.b, self.u, self.t, self.d = (np.zeros((*self.shape, 3), np.float32) for _ in range(4))
        x = np.random.default_rng(0).standard_normal((*self.shape, 3)).astype(np.float32)
        for _ in range(12):  # power iteration
            x *= self.inv_diag > 0
            size = float(np.sqrt(_dot(x, x)))
            x /= size
            self.apply(x, self.t)
            x = self.inv_diag * self.t
            self.top = float(np.sqrt(_dot(x, x)))

    def smooth(self, from_zero: bool) -> None:
        """Chebyshev polynomial in D^-1 K, aimed at the upper part of the spectrum.

        Before and after the coarse correction it is the same polynomial, so the V-cycle stays
        symmetric, which conjugate gradients need.
        """
        hi = 1.15 * self.top  # power iteration approaches from below
        lo = hi / self.span
        theta, delta = (hi + lo) / 2, (hi - lo) / 2
        rho = delta / theta
        self.d[:] = 0
        if from_zero:
            self.u[:] = 0
            self.t[:] = 0
        else:
            self.apply(self.u, self.t)
        keep, go = np.float32(0), np.float32(1 / theta)
        for k in range(self.degree):
            if k:
                self.apply(self.u, self.t)
                new = 1 / (2 * theta / delta - rho)
                keep, go = np.float32(new * rho), np.float32(2 * new / delta)
                rho = new
            _smooth(self.b, self.t, self.inv_diag, self.d, self.u, keep, go)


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
        ke32 = self.ke.astype(np.float32)
        # Bound to the arrays, not to self: a reference cycle would keep every old cell in memory.
        self.levels = [self._level(self.shape, _scatter(self.e, np.diag(self.ke).copy()),
                                   lambda u, out, e=self.e, ke=ke32: _apply(e, ke, u, out))]  # fmt: skip
        self._coarsen()
        self.iterations = 0

    def _coarsen(self) -> None:
        """Galerkin coarse operators, K_coarse = P' K P.

        Averaging the moduli instead would let thin struts look like a stiff continuum, and the
        coarse grids would stop helping. From the second coarse grid on, each brick keeps its own
        24 x 24 matrix. On the first one those would take most of the memory, so there the bricks
        are put together from their voxels each time, and exist only a slab at a time in set-up.
        """
        if not _can_halve(self.shape):
            self._finish_coarsest()
            return
        p = _child_interpolation()
        pkp = np.einsum("cda,de,ceb->cab", p, self.ke, p)
        nx, ny, nz = shape = tuple(n // 2 for n in self.shape)
        deeper = _can_halve(shape)
        km = np.empty((nx // 2, ny // 2, nz // 2, 24, 24), np.float32) if deeper else None
        corner = np.empty((*shape, 24))
        for i in range(0, nx, 2):
            slab = np.empty((min(2, nx - i), ny, nz, 24, 24), np.float32)
            _galerkin_first(self.e[2 * i : 2 * i + 4], pkp, slab)
            corner[i : i + 2] = np.einsum("...aa->...a", slab)
            if deeper:
                _galerkin_next(slab, p, km[i // 2 : i // 2 + 1])
        pkp32 = pkp.astype(np.float32)
        self.levels.append(self._level(shape, _sum_corners(corner),
                                       lambda u, out, e=self.e, m=pkp32: _apply_first(e, m, u, out)))  # fmt: skip
        while deeper:
            shape = km.shape[:3]
            diag = _sum_corners(np.einsum("...aa->...a", km))
            self.levels.append(self._level(shape, diag, lambda u, out, m=km: _apply_coarse(m, u, out)))
            deeper = _can_halve(shape)
            if deeper:
                nxt = np.empty((*(n // 2 for n in shape), 24, 24), np.float32)
                _galerkin_next(km, p, nxt)
                km = nxt
        self._finish_coarsest()

    def _finish_coarsest(self) -> None:
        """Invert the coarsest grid outright if it is small. Otherwise smooth it hard."""
        lv = self.levels[-1]
        n = 3 * int(np.prod(lv.shape))
        if n > 1500:
            lv.degree, lv.span = 40, 1000.0
            return
        k, x = np.empty((n, n)), np.zeros((*lv.shape, 3), np.float32)
        for i in range(n):
            x.flat[i] = 1
            lv.apply(x, lv.t)
            k[i] = lv.t.ravel()
            x.flat[i] = 0
        w, v = np.linalg.eigh((k + k.T) / 2)
        w = np.where(w > 1e-5 * w.max(), 1 / np.maximum(w, 1e-300), 0)  # rigid shifts and empty nodes
        lv.inverse = ((v * w) @ v.T).astype(np.float32)

    @staticmethod
    def _level(shape, d, apply) -> _Level:
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > 1e-14 * d.max()).astype(np.float32)
        return _Level(shape, apply, inv)

    def _vcycle(self, k: int = 0) -> None:
        """Improve levels[k].u, from zero, as a solution of K u = levels[k].b."""
        lv = self.levels[k]
        if lv.inverse is not None:
            lv.u[:] = (lv.inverse @ lv.b.ravel()).reshape(lv.u.shape)
            return
        lv.smooth(from_zero=True)
        if k + 1 == len(self.levels):
            return
        lv.apply(lv.u, lv.t)
        np.subtract(lv.b, lv.t, out=lv.t)
        _restrict(lv.t, self.levels[k + 1].b)
        self._vcycle(k + 1)
        _prolong_add(self.levels[k + 1].u, lv.u)
        lv.smooth(from_zero=False)

    def _precondition(self, r, z) -> None:
        size = np.abs(r).max() or 1.0  # keeps single precision in range
        self.levels[0].b[:] = r / size
        self._vcycle()
        np.multiply(self.levels[0].u, size, out=z)

    def solve(self, strain, tol: float = 1e-6, u0: np.ndarray | None = None, max_iter: int = 2000) -> np.ndarray:
        """Periodic displacement fluctuation caused by a uniform macroscopic strain (Voigt)."""
        b = -_scatter(self.e, self.fe @ np.asarray(strain, float))
        u = np.zeros_like(b) if u0 is None else u0.copy()
        r, z, q = b.copy(), np.empty_like(b), np.empty_like(b)
        if u0 is not None:
            _apply(self.e, self.ke, u, q)
            r -= q
        norm = np.sqrt(_dot(b, b))
        self.iterations = 0
        if norm < 1e-13 * np.abs(self.fe @ np.asarray(strain, float)).max() * np.sqrt(b.size):
            return u * 0  # uniform material: no fluctuation
        self._precondition(r, z)
        p, rz = z.copy(), _dot(r, z)
        while np.sqrt(_dot(r, r)) > tol * norm:
            if self.iterations >= max_iter:
                raise RuntimeError(f"no convergence in {max_iter} iterations")
            self.iterations += 1
            _apply(self.e, self.ke, p, q)
            alpha = rz / _dot(p, q)
            _axpy(alpha, p, u)
            _axpy(-alpha, q, r)
            self._precondition(r, z)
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
