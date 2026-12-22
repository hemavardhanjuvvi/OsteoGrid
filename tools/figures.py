# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Draw docs/*.png from the npz that examples/turn_the_load.py writes."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).parent.parent
sys.path.insert(0, str(root))
from asthi import angle_between  # noqa: E402

plt.style.use(root / "tools/style.mplstyle")
d = np.load(root / "docs/turn_the_load.npz")
adapt, tilt = int(d["adapt"]), float(d["tilt"])
step = np.arange(len(d["bvtv"]))
old = [0, 0, 1]
new = [np.sin(np.radians(tilt)), 0, np.cos(np.radians(tilt))]
ez = np.array([1 / np.linalg.inv(c)[2, 2] for c in d["stiffness"]])
ex = np.array([1 / np.linalg.inv(c)[0, 0] for c in d["stiffness"]])

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
a, b, c = axes
a.plot(step, 100 * d["bvtv"], label="bone fraction (%)")
a.plot(step, 100 * d["anisotropy"], label="anisotropy (%)")
a.set(title="The block sheds bone and takes a grain", xlabel="remodelling step")
a.legend(loc="center right")
b.plot(step, ez, label="along the first load")
b.plot(step, ex, label="across it")
b.set(title="Apparent stiffness (MPa)", xlabel="remodelling step")
b.legend(loc="lower right")
c.plot(step, [angle_between(v, old) for v in d["axis"]], label="from the first load")
c.plot(step, [angle_between(v, new) for v in d["axis"]], label="from the turned load")
c.set(title="Angle of the trabecular axis (deg)", xlabel="remodelling step")
c.legend(loc="center right")
for ax in axes:
    ax.axvline(adapt, color="#191919", lw=1, ls=(0, (4, 3)))
    ax.annotate("load turns", (adapt, ax.get_ylim()[1]), xytext=(3, -11), textcoords="offset points", fontsize=8.5, color="#666666")  # fmt: skip
fig.savefig(root / "docs/adaptation.png")

# Slices through the block, at the start, once adapted, and after the turn.
snaps = d["snaps"] / 255.0
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), layout="constrained")
titles = ["random sponge, unloaded", f"{adapt} steps, load vertical", f"{len(step) - adapt} more, load turned {tilt:.0f}°"]
for ax, s, t in zip(axes, snaps, titles):
    ax.imshow(s[:, s.shape[1] // 2].T, cmap="bone_r", origin="lower", vmin=0, vmax=1, interpolation="nearest")
    ax.set(title=t, xticks=[], yticks=[])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
axes[0].set_ylabel("load direction")
fig.savefig(root / "docs/slices.png")
