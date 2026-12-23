# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Numbers that describe a trabecular structure."""

from __future__ import annotations

import numba as nb
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label


def fabric(density: np.ndarray, sigma: float = 1.0, periodic: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Surface-normal fabric tensor: how the bone surface is oriented.

    Returns ascending eigenvalues (summing to 1) and eigenvectors as columns. Surfaces run along
    the trabeculae, so few normals point that way: column 0 is the main trabecular direction.
    A scan does not repeat, so pass ``periodic=False`` for one; its cut faces are then left out.
    """
    f = gaussian_filter(density.astype(float), sigma, mode="wrap" if periodic else "nearest")
    g = np.stack([(np.roll(f, -1, a) - np.roll(f, 1, a)) / 2 for a in range(3)])
    if not periodic:
        g = g[:, 1:-1, 1:-1, 1:-1]
    m = np.linalg.norm(g, axis=0)
    keep = m > 1e-6 * max(m.max(), 1e-300)
    n = g[:, keep]
    h = (n / m[keep]) @ n.T
    w, v = np.linalg.eigh(h / np.trace(h))
    return w, v


def angle_between(axis: np.ndarray, target: np.ndarray) -> float:
    """Degrees between two undirected axes."""
    a, b = np.asarray(axis, float), np.asarray(target, float)
    return float(np.degrees(np.arccos(np.clip(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b), 0, 1))))


def largest_component(mask: np.ndarray, periodic: bool = True) -> np.ndarray:
    """Keep the biggest face-connected piece."""
    lab, n = label(mask)
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ax in range(3) if periodic else ():
        a, b = np.take(lab, 0, ax).ravel(), np.take(lab, -1, ax).ravel()
        for i, j in set(zip(a[(a > 0) & (b > 0)], b[(a > 0) & (b > 0)])):
            parent[find(i)] = find(j)
    root = np.array([find(i) for i in range(n + 1)])[lab]
    size = np.bincount(root.ravel())
    size[0] = 0
    return root == size.argmax()


def local_thickness(mask: np.ndarray, periodic: bool = False) -> np.ndarray:
    """Diameter, in voxels, of the largest ball that fits in the structure and covers each voxel.

    This is the model-free definition of Hildebrand & Ruegsegger (1997), the usual Tb.Th. Apply it to the marrow for
    Tb.Sp. Ball centres are tried at voxel centres, faces, edges and corners. Plates come out right to within half a
    voxel and round struts up to one voxel thin, so aim for struts of five voxels or more. Unless the image is
    periodic, bone is taken to go on as it is beyond the edge.
    """
    mask = np.asarray(mask, bool)
    out = np.zeros(mask.shape)
    if not mask.any() or mask.all():
        out[mask] = np.inf
        return out
    pad = int(np.ceil(distance_transform_edt(mask).max())) + 1
    if periodic:
        pad = min(pad, min(mask.shape))
    m = np.pad(mask, pad, mode="wrap" if periodic else "edge")
    # Points at half-voxel steps. Odd indices are voxel centres. A point is inside if every voxel it touches is bone.
    fine = np.zeros(tuple(2 * n + 1 for n in m.shape), bool)
    fine[1::2, 1::2, 1::2] = m
    for a in range(3):
        f = np.moveaxis(fine, a, 0)
        f[2:-1:2] = f[1:-2:2] & f[3::2]
        f[0], f[-1] = f[1], f[-2]
    # Distance to the nearest marrow voxel's centre, less the half voxel from there to the surface. Distance to the
    # voxel's corners would be shorter, and would make every curved surface look too thin.
    marrow = np.ones(fine.shape, bool)
    marrow[1::2, 1::2, 1::2] = m
    d = np.where(fine, np.maximum(distance_transform_edt(marrow) - 1, 0), 0)
    balls = np.argwhere(_ridge(d))
    r = d[tuple(balls.T)]
    order = np.argsort(-r)
    return _paint(balls[order].astype(np.int64), r[order], m, pad, out)


@nb.njit(parallel=True, cache=True)
def _ridge(d):
    """Drop balls that lie wholly inside the ball of a neighbour."""
    keep = np.zeros(d.shape, np.bool_)
    nx, ny, nz = d.shape
    for i in nb.prange(nx):
        for j in range(ny):
            for k in range(nz):
                if d[i, j, k] == 0:
                    continue
                inside = False
                for a in range(-1, 2):
                    for b in range(-1, 2):
                        for c in range(-1, 2):
                            x, y, z = i + a, j + b, k + c
                            if (a or b or c) and 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
                                if d[x, y, z] >= d[i, j, k] + np.sqrt(a * a + b * b + c * c) - 1e-9:
                                    inside = True
                keep[i, j, k] = not inside
    return keep


@nb.njit(parallel=True, cache=True)
def _paint(balls, r, m, pad, out):
    """Give every voxel the largest ball that contains its centre. Balls come largest first; slabs run in parallel."""
    nx, ny, nz = out.shape
    for i in nb.prange(nx):
        x = 2 * (i + pad) + 1
        for q in range(len(r)):
            dx = x - balls[q, 0]
            reach = r[q] + 1  # half a voxel more, so that the ball also claims voxels it only partly covers
            left = reach * reach - dx * dx
            if left <= 0:
                continue
            w = np.sqrt(left)
            for j in range(max(0, int((balls[q, 1] - w - 1) // 2 - pad)), min(ny, int((balls[q, 1] + w) // 2 - pad) + 1)):
                dy = 2 * (j + pad) + 1 - balls[q, 1]
                rest = left - dy * dy
                if rest <= 0:
                    continue
                v = np.sqrt(rest)
                for k in range(max(0, int((balls[q, 2] - v - 1) // 2 - pad)), min(nz, int((balls[q, 2] + v) // 2 - pad) + 1)):
                    dz = 2 * (k + pad) + 1 - balls[q, 2]
                    if dz * dz < rest and out[i, j, k] == 0 and m[i + pad, j + pad, k + pad]:
                        out[i, j, k] = r[q]  # a radius in half voxels is a diameter in voxels
    return out


def connectivity(mask: np.ndarray) -> int:
    """1 minus the Euler number, after Odgaard & Gundersen (1993): the struts that could be cut without a single
    connected piece falling apart. Voxels that share a corner count as joined."""
    m = np.pad(np.asarray(mask, bool), 1)
    count = m.sum()  # bricks
    for axes, sign in (((0,), -1), ((1,), -1), ((2,), -1), ((0, 1), 1), ((0, 2), 1), ((1, 2), 1), ((0, 1, 2), -1)):
        touched = m
        for a in axes:  # faces, edges and corners that belong to at least one brick
            touched = touched | np.roll(touched, 1, a)
        count = count + sign * touched.sum()
    return int(1 + count)
