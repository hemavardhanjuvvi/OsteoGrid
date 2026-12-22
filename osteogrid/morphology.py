# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Numbers that describe a trabecular structure."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label


def fabric(density: np.ndarray, sigma: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Surface-normal fabric tensor: how the bone surface is oriented.

    Returns ascending eigenvalues (summing to 1) and eigenvectors as columns. Surfaces run along
    the trabeculae, so few normals point that way: column 0 is the main trabecular direction.
    """
    f = gaussian_filter(density.astype(float), sigma, mode="wrap")
    g = np.stack([(np.roll(f, -1, a) - np.roll(f, 1, a)) / 2 for a in range(3)])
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


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep the biggest face-connected piece of a periodic image."""
    lab, n = label(mask)
    parent = np.arange(n + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ax in range(3):
        a, b = np.take(lab, 0, ax).ravel(), np.take(lab, -1, ax).ravel()
        for i, j in set(zip(a[(a > 0) & (b > 0)], b[(a > 0) & (b > 0)])):
            parent[find(i)] = find(j)
    root = np.array([find(i) for i in range(n + 1)])[lab]
    size = np.bincount(root.ravel())
    size[0] = 0
    return root == size.argmax()


def thickness(mask: np.ndarray) -> float:
    """Mean plate-model thickness in voxels: 2 x volume / surface area, with the surface from a distance map."""
    d = distance_transform_edt(np.pad(mask, 1, mode="wrap"))[1:-1, 1:-1, 1:-1]
    # Voxels whose centre lies within one voxel of the surface form a shell of known thickness.
    shell = ((d > 0) & (d <= 1)).sum()
    return 2 * mask.sum() / shell if shell else float("inf")
