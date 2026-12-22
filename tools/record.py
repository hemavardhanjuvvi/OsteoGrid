# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Record one run for the browser viewer: python tools/record.py  (about ten minutes on two cores).

Writes demo/bone.bin.gz, every fourth step of the 48^3 run with random start 1, at 16 grey levels, and
demo/bone.json with the numbers that go with it.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).parent.parent
sys.path[:0] = [str(root), str(root / "examples")]
from turn_the_load import Bone, Mechanostat, angle_between, loads, seed_structure  # noqa: E402

N, SEED, ADAPT, TURNED, TILT, EVERY = 48, 1, 50, 150, 45.0, 4
VERTICAL = np.array([0, 0, 1.0])


def modulus(stiffness, x, y, z):
    v = np.array([x * x, y * y, z * z, y * z, x * z, x * y])
    return 1 / (v @ np.linalg.inv(stiffness) @ v)


bone = Bone(seed_structure(N, seed=SEED), loads(0), rule=Mechanostat(setpoint=2.5e-3, reach=1.5))
s = np.sin(np.radians(TILT))
frames, info = [], []
for step in range(ADAPT + TURNED + 1):
    if step == ADAPT:
        bone.loads = loads(TILT)
    before = bone.density.copy()
    r = bone.step()
    if step % EVERY == 0 or step == ADAPT:
        frames.append(np.round(before * 15).astype(np.uint8))
        info.append({"step": step, "bone": round(float(r.volume_fraction), 4), "angle": round(float(angle_between(r.fabric_axis, VERTICAL)), 1),
                     "first": round(modulus(r.stiffness, 0, 0, 1)), "second": round(modulus(r.stiffness, s, 0, s))})  # fmt: skip
        print(info[-1], flush=True)
a = np.stack(frames)
packed = (a[:, :, :, 0::2] | (a[:, :, :, 1::2] << 4)).tobytes()
(root / "demo").mkdir(exist_ok=True)
(root / "demo/bone.bin.gz").write_bytes(gzip.compress(packed, 9, mtime=0))
(root / "demo/bone.json").write_text(json.dumps({"n": N, "turned_at": ADAPT, "tilt": TILT, "frames": info}))
print(len(frames), "frames", (root / "demo/bone.bin.gz").stat().st_size)
