# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Wolff's law in a box: adapt a block of bone to its load, turn the load, and see what it does.

    python examples/turn_the_load.py 48 1 2 3     # voxels per side, then random starts

About eight minutes per start at 48^3 on two cores. Writes docs/turn_the_load.npz for tools/figures.py.

The turn is 45 degrees for a reason. The block repeats in all directions, and a straight strut can
only close on itself across a repeating cube at certain angles; 45 degrees is one of them. At 40
degrees the box itself would hold the struts back.
"""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from osteogrid import Bone, Mechanostat, angle_between, largest_component, rotate_stress

MAIN, SIDE, SPREAD = -1.5, -0.45, 15  # MPa, MPa, degrees


def loads(tilt):
    """A strong load that wanders by SPREAD degrees, as steps do, and weaker loads across it.

    Without the wandering the block would keep no stiffness in directions it never feels, and
    would end up as a mechanism.
    """
    main = [rotate_stress([0, 0, MAIN, 0, 0, 0], axis, s * SPREAD) for axis in "xy" for s in (-1, 1)]
    side = [rotate_stress([SIDE, 0, 0, 0, 0, 0], "z", a) for a in (0, 45, 90, 135)]
    return [(rotate_stress(s, "y", tilt), w) for group, w in ((main, 1.0), (side, 2.0)) for s in group]


def seed_structure(n, fraction=0.35, blob=0.08, seed=1):
    """An isotropic random sponge, so any direction in the result comes from the load."""
    f = gaussian_filter(np.random.default_rng(seed).standard_normal((n, n, n)), blob * n, mode="wrap")
    return largest_component(np.abs(f) < np.quantile(np.abs(f), fraction)).astype(float)


def run(n, seed, adapt=50, turned=150, tilt=45, report=10):
    bone = Bone(seed_structure(n, seed=seed), loads(0), rule=Mechanostat(setpoint=2.5e-3, reach=1.5))
    snaps, t0 = [bone.density.copy()], time.time()
    old, new = [0, 0, 1], [np.sin(np.radians(tilt)), 0, np.cos(np.radians(tilt))]
    for step in range(adapt + turned):
        if step == adapt:
            snaps.append(bone.density.copy())
            bone.loads = loads(tilt)
        r = bone.step()
        if step % report == 0 or step == adapt + turned - 1:
            print(f"start {seed} step {step:3d}  BV/TV {r.volume_fraction:.3f}  anisotropy {r.anisotropy:.2f}  axis "
                  f"{angle_between(r.fabric_axis, old):4.1f} deg from the first load, "
                  f"{angle_between(r.fabric_axis, new):4.1f} from the second  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    snaps.append(bone.density.copy())
    h = bone.history
    return {"snaps": (np.array(snaps) * 255).astype(np.uint8), "axis": np.array([r.fabric_axis for r in h]),
            "bvtv": np.array([r.volume_fraction for r in h]), "stiffness": np.array([r.stiffness for r in h]),
            "anisotropy": np.array([r.anisotropy for r in h])}  # fmt: skip


if __name__ == "__main__":
    n, seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 48, [int(a) for a in sys.argv[2:]] or [1, 2, 3]
    out = {"seeds": seeds, "adapt": 50, "tilt": 45}
    for s in seeds:
        out |= {f"{k}_{s}": v for k, v in run(n, s).items()}
        np.savez_compressed(Path(__file__).parent.parent / "docs/turn_the_load.npz", **out)
