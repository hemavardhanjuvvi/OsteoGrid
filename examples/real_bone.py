# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""A real sample of human trabecular bone, against a published CalculiX result.

    python examples/real_bone.py          # downloads 8 MB once, then takes about a minute

The scan is specimen 3155_D_4_bc of the Living Human Digital Library (LTM, Istituto Ortopedico Rizzoli, Bologna),
19.5 µm voxels, cropped to 200³ by the authors of ciclope (Iori et al., https://github.com/gianthk/ciclope). Their
example 01 turns it into a voxel model and squeezes it in CalculiX. This script builds the same voxels and does the
same test. The scan is not part of this repository.
"""

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, zoom

from osteogrid import compress, largest_component
from osteogrid.scan import read

COMMIT = "bc92769aabe4a8611a9fb3f545ec95ea7953ca2a"
SOURCE = f"https://raw.githubusercontent.com/gianthk/ciclope/{COMMIT}/test_data/LHDL/3155_D_4_bc/cropped/"
VOXEL, FORCE, SHORTENING = 0.0195, 247.3045, 0.04  # mm; N, from results/3155_D_4_bc_voxelFE.dat; mm


def scan(folder: Path) -> np.ndarray:
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(i):
        name = f"3155_D_4_bc_{i:04d}.tif"
        if not (folder / name).exists():
            with urllib.request.urlopen(SOURCE + name, timeout=60) as r:
                (folder / name).write_bytes(r.read())

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(fetch, range(200)))
    return read(folder)


def segment(grey: np.ndarray) -> np.ndarray:
    """ciclope's example 01: blur, halve, threshold at 63, close with a ball of radius 3, keep the largest piece."""
    half = zoom(gaussian_filter(grey.astype(float), 1, mode="nearest"), 0.5, order=2)
    ball = ((np.indices((7, 7, 7)) - 3) ** 2).sum(0) <= 9
    bone = binary_erosion(binary_dilation(half > 63, ball), ball, border_value=1)
    return largest_component(bone, periodic=False)


if __name__ == "__main__":
    bone = segment(scan(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".cache/osteogrid/3155_D_4_bc"))
    side = 200 * VOXEL
    calculix = (FORCE / side**2) / (SHORTENING / side)
    ours = compress(bone * 18_000.0, axis=0, platens="glued below")
    free = compress(bone * 18_000.0, axis=0)
    print(f"voxels of bone              {bone.sum()}   (ciclope reports 247062)")
    print(f"CalculiX, one end glued     {calculix:.1f} MPa")
    print(f"OsteoGrid, one end glued    {ours.apparent_modulus:.1f} MPa   {100 * (ours.apparent_modulus / calculix - 1):+.2f} %, {ours.iterations} iterations")
    print(f"OsteoGrid, both ends smooth {free.apparent_modulus:.1f} MPa")
