# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Draw docs/adaptation.png and docs/slices.png from the npz that examples/turn_the_load.py writes."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent.parent
sys.path.insert(0, str(root))
from osteogrid import angle_between  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#b8501a", "#6b6b6b"
d = np.load(root / "docs/turn_the_load.npz")
adapt, tilt, seeds = int(d["adapt"]), float(d["tilt"]), d["seeds"]
seeds = [s for s in seeds if f"axis_{s}" in d]
old, new = np.array([0, 0, 1.0]), np.array([np.sin(np.radians(tilt)), 0, np.cos(np.radians(tilt))])


def style():
    plt.style.use(root / "tools/style.mplstyle")
    plt.rcParams.update({"axes.titlesize": 9, "axes.titleweight": "normal", "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": False, "savefig.dpi": 300})  # fmt: skip


def modulus(stiffness, direction):
    """Apparent Young's modulus along a direction, from the 6 x 6 matrix (engineering shears)."""
    x, y, z = direction
    v = np.array([x * x, y * y, z * z, y * z, x * z, x * y])
    return 1 / (v @ np.linalg.inv(stiffness) @ v)


def adaptation():
    style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained")
    a, b, c = axes
    for i, s in enumerate(seeds):
        step = np.arange(len(d[f"bvtv_{s}"]))
        lab = lambda t, i=i: t if i == 0 else None  # noqa: E731
        a.plot(step, 100 * d[f"bvtv_{s}"], color=BLUE, lw=1.2)
        b.plot(step, [modulus(m, old) for m in d[f"stiffness_{s}"]], color=GREY, lw=1.2, ls=(0, (4, 2)), label=lab("along the first load"))
        b.plot(step, [modulus(m, new) for m in d[f"stiffness_{s}"]], color=ORANGE, lw=1.2, label=lab("along the second"))
        c.plot(step, [angle_between(v, old) for v in d[f"axis_{s}"]], color=BLUE, lw=1.2)
    a.set(title="Idle bone goes", ylabel="bone fraction (%)", ylim=(0, 40))
    b.set(title="Stiffness follows the load", ylabel="apparent modulus (MPa)", ylim=(0, None))
    b.legend(loc="lower right", handlelength=1.6)
    c.axhline(tilt, color=ORANGE, lw=1)
    c.text(2, tilt + 1.5, "second load", fontsize=8, color=ORANGE)
    c.set(title="The grain turns too", ylabel="grain angle from vertical (°)", ylim=(0, 90), yticks=[0, 15, 30, 45, 60, 75, 90])
    for ax in axes:
        ax.set(xlabel="remodelling step", xticks=[0, 50, 100, 150, 200])
        ax.axvline(adapt, color=GREY, lw=1, ls=(0, (1, 2)))
    a.text(adapt + 4, 37, "load turns 45°", fontsize=8, color=GREY)
    return fig


def slices():
    style()
    snaps = d[f"snaps_{seeds[0]}"] / 255.0
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.64), layout="constrained")
    total = len(d[f"bvtv_{seeds[0]}"])
    titles = ["Random sponge", f"After {adapt} steps, load vertical", f"{total - adapt} steps after a 45° turn"]
    for ax, s, t in zip(axes, snaps, titles):
        n = s.shape[0]
        slab = s[:, n // 2 - 2 : n // 2 + 3].max(axis=1)  # five voxels deep, so struts show as struts
        ax.imshow(np.tile(slab, (2, 2)).T, cmap="bone_r", origin="lower", vmin=0, vmax=1.15, interpolation="nearest")
        ax.set(title=t, xticks=[], yticks=[])
        ax.spines[:].set_visible(True)
    for ax, v in zip(axes[1:], (old, new)):  # the main load, as a pair of arrows squeezing the block
        m, r = snaps.shape[1] - 0.5, 0.92 * snaps.shape[1]
        for sign in (-1, 1):
            tip = (m + sign * 0.62 * r * v[0], m + sign * 0.62 * r * v[2])
            tail = (m + sign * r * v[0], m + sign * r * v[2])
            ax.annotate("", tip, tail, arrowprops={"arrowstyle": "-|>", "color": "#d1310c", "lw": 2, "mutation_scale": 14})
    return fig


FIGURES = {"adaptation": adaptation, "slices": slices}
if __name__ == "__main__":
    for name, draw in FIGURES.items():
        draw().savefig(root / f"docs/{name}.png")
