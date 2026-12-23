# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Draw docs/real_bone.png: the scanned sample under compression, coloured by how hard the tissue works."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numba as nb
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter

root = Path(__file__).parent.parent
sys.path[:0] = [str(root), str(root / "examples")]
from real_bone import VOXEL, scan, segment  # noqa: E402

from osteogrid import compress  # noqa: E402


@nb.njit
def at(f, x, y, z):
    i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    if min(i, j, k) < 0 or i >= f.shape[0] - 1 or j >= f.shape[1] - 1 or k >= f.shape[2] - 1:
        return 0.0
    a, b, c, s = x - i, y - j, z - k, 0.0
    for p in range(2):
        for q in range(2):
            for r in range(2):
                s += (a if p else 1 - a) * (b if q else 1 - b) * (c if r else 1 - c) * f[i + p, j + q, k + r]
    return s


@nb.njit(parallel=True)
def shoot(f, soft, value, right, up, back, lamp, size, reach):
    """Orthographic view: march to the bone surface, light it, and read the tissue value there."""
    shade, tone = np.full((size, size), np.nan), np.full((size, size), np.nan)
    mid = (np.array(f.shape) - 1) / 2
    for a in nb.prange(size):
        for b in range(size):
            u, v = (b / size - 0.5) * 2 * reach, (0.5 - a / size) * 2 * reach
            o = mid + u * right + v * up + 95 * back
            last = 0.0
            for s in range(760):
                p = o - 0.25 * s * back
                now = at(f, p[0], p[1], p[2])
                if now > 0.5:
                    p = p + 0.25 * back * (now - 0.5) / max(now - last, 1e-6)
                    n = np.zeros(3)
                    for c in range(3):
                        d = np.zeros(3)
                        d[c] = 1.0
                        q, w = p + d, p - d
                        n[c] = at(f, w[0], w[1], w[2]) - at(f, q[0], q[1], q[2])
                    n /= max(np.sqrt((n * n).sum()), 1e-9)
                    q = p + 4 * n
                    open_ = 1 - min(1.0, at(soft, q[0], q[1], q[2]) * 1.7)
                    shade[a, b] = (0.35 + 0.65 * max((n * lamp).sum(), 0.0)) * (0.35 + 0.65 * open_) * (0.72 + 0.28 * (1 - s / 760))
                    q = p - 0.8 * n
                    tone[a, b] = at(value, q[0], q[1], q[2])
                    break
                last = now
    return shade, tone


bone = segment(scan(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache/osteogrid/3155_D_4_bc"))
r = compress(bone * 18_000.0, axis=0)
strain = np.sqrt(2 * r.energy_density / 18_000.0)  # effective tissue strain per unit of apparent strain
work = np.sort(r.energy_density[bone])[::-1]
print(f"the hardest working tenth of the bone stores {100 * work[: len(work) // 10].sum() / work.sum():.0f} % of the energy")
print(f"the idlest half stores {100 * work[len(work) // 2 :].sum() / work.sum():.1f} %")
w = gaussian_filter(bone.astype(float), 0.8)
value = gaussian_filter(strain * bone, 0.8) / np.maximum(w, 1e-3)
pad = lambda x: np.pad(np.moveaxis(x, 0, 2), 2)  # noqa: E731  the load axis points up
yaw, pitch = np.radians(35), np.radians(18)
back = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
up = np.cross(back, right)
lamp = -0.45 * right + 0.55 * up + 0.7 * back
shade, tone = shoot(pad(w), pad(gaussian_filter(bone.astype(float), 4)), pad(value), right, up, back, lamp / np.linalg.norm(lamp), 1100, 78.0)

plt.style.use(root / "tools/style.mplstyle")
fig, ax = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
cmap, top = plt.get_cmap("magma"), 1.0
rgb = cmap(0.12 + 0.85 * np.clip(np.nan_to_num(tone) / top, 0, 1))[..., :3] * np.nan_to_num(shade)[..., None] * 1.25
ax.imshow(np.where(np.isnan(shade)[..., None], 1.0, np.clip(rgb, 0, 1)), interpolation="antialiased")
ax.axis("off")
scale = plt.cm.ScalarMappable(cmap=ListedColormap(cmap(np.linspace(0.12, 0.97, 256))))
scale.set_clim(0, top)
fig.colorbar(scale, ax=ax, shrink=0.6, label="strain in the tissue / strain of the whole sample")
ax.set_title(f"{bone.shape[0] * 2 * VOXEL:.1f} mm of human bone, squeezed from above", fontsize=11)
fig.savefig(root / "docs/real_bone.png", dpi=170)
