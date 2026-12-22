# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Wolff's law in a box: adapt a block of bone to its load, turn the load, and watch it follow.

    python examples/turn_the_load.py [voxels per side]

Writes docs/turn_the_load.npz, which tools/figures.py draws.
"""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from asthi import Bone, Mechanostat, angle_between, largest_component, rotate_stress

MAIN, SIDE = -1.5, -0.45  # MPa: a strong vertical load and weaker loads across it


def loads(tilt):
    """Three load cases, turned together about the y axis."""
    cases = [([0, 0, MAIN, 0, 0, 0], 1.0), ([SIDE, 0, 0, 0, 0, 0], 1.0), ([0, SIDE, 0, 0, 0, 0], 1.0)]
    return [(rotate_stress(s, "y", tilt), w) for s, w in cases]


def seed_structure(n, fraction=0.35, blob=2.6, seed=4):
    """An isotropic random sponge, so any direction in the result comes from the load."""
    f = gaussian_filter(np.random.default_rng(seed).standard_normal((n, n, n)), blob, mode="wrap")
    return largest_component(np.abs(f) < np.quantile(np.abs(f), fraction)).astype(float)


def main(n=48, adapt=60, turned=120, tilt=40):
    t0 = time.time()
    bone = Bone(seed_structure(n), loads(0), rule=Mechanostat(setpoint=2.5e-3, reach=1.5))
    snaps = [bone.density.copy()]
    for step in range(adapt + turned):
        if step == adapt:
            snaps.append(bone.density.copy())
            bone.loads = loads(tilt)
        r = bone.step()
        if step % 10 == 0:
            now = 0 if step < adapt else tilt
            axis = [np.sin(np.radians(now)), 0, np.cos(np.radians(now))]
            print(f"{step:4d} BV/TV {r.volume_fraction:.3f}  anisotropy {r.anisotropy:.2f}  "
                  f"off-axis {angle_between(r.fabric_axis, axis):5.1f} deg  its {r.iterations}  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    snaps.append(bone.density.copy())
    h = bone.history
    out = Path(__file__).parent.parent / "docs/turn_the_load.npz"
    np.savez_compressed(
        out, snaps=(np.array(snaps) * 255).astype(np.uint8), axis=np.array([r.fabric_axis for r in h]),
        bvtv=np.array([r.volume_fraction for r in h]), stiffness=np.array([r.stiffness for r in h]),
        anisotropy=np.array([r.anisotropy for r in h]), adapt=adapt, tilt=tilt)  # fmt: skip


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
