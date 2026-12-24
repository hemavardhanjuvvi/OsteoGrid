# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""From a micro-CT scan to the numbers a bone laboratory reports.

    osteogrid scan.tif --voxel 0.0195 --threshold 63
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .compression import compress
from .morphology import connectivity, fabric, largest_component, local_thickness


def read(path: str | Path) -> np.ndarray:
    """A .npy file, a multi-page TIFF, or a folder with one TIFF per slice, taken in the order of their names."""
    path = Path(path)
    if path.suffix == ".npy":
        image = np.load(path)
    else:
        import tifffile

        pages = sorted(p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff")) if path.is_dir() else [path]
        if not pages:
            raise ValueError(f"no TIFF slices in {path}")
        image = np.stack([tifffile.imread(p) for p in pages]) if path.is_dir() else tifffile.imread(path)
    if image.ndim != 3:
        raise ValueError(f"need a 3-D image, got shape {image.shape}")
    return image


def otsu(image: np.ndarray, bins: int = 256) -> float:
    """The threshold that splits the grey values into the two most compact groups."""
    if not image.size or image.min() == image.max():
        raise ValueError("the image has a single grey value, so there is nothing to split; give a threshold")
    n, edges = np.histogram(image, bins)
    x = (edges[1:] + edges[:-1]) / 2
    below, total = np.cumsum(n), n.sum()
    mass = np.cumsum(n * x)
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = (mass[-1] * below / total - mass) ** 2 / (below * (total - below))
    return float(edges[1:][np.nanargmax(spread)])


@dataclass
class Report:
    """Lengths in mm, moduli in MPa."""

    size: tuple[float, float, float]
    voxel: float
    volume_fraction: float  # BV/TV
    thickness: float  # Tb.Th
    thickness_sd: float
    separation: float  # Tb.Sp
    connectivity_density: float  # Conn.D, 1/mm3
    anisotropy: float  # ratio of the largest to the smallest fabric eigenvalue
    main_direction: tuple[float, float, float]
    apparent_modulus: dict[str, float]
    tissue_modulus: float
    platens: str
    dropped: float  # share of the bone voxels that were loose pieces

    def __str__(self) -> str:
        m = "  ".join(f"{k} {v:.0f}" for k, v in self.apparent_modulus.items())
        rows = [("sample", " x ".join(f"{x:.2f}" for x in self.size) + " mm"), ("BV/TV", f"{100 * self.volume_fraction:.1f} %"),
                ("Tb.Th", f"{self.thickness:.3f} ± {self.thickness_sd:.3f} mm"), ("Tb.Sp", f"{self.separation:.3f} mm"),
                ("Conn.D", f"{self.connectivity_density:.2f} /mm³"), ("fabric", f"{self.anisotropy:.2f}, along " + ", ".join(f"{x:.2f}" for x in self.main_direction)),
                ("stiffness", f"{m} MPa ({self.platens} platens, tissue at {self.tissue_modulus:.0f} MPa)")]  # fmt: skip
        out = "\n".join(f"{a:10} {b}" for a, b in rows)
        if self.thickness < 4 * self.voxel:
            out += f"\ncareful: struts average only {self.thickness / self.voxel:.1f} voxels; thickness and stiffness need a finer image"
        return out


def analyse(bone: np.ndarray, voxel: float = 1.0, modulus: float = 18_000.0, platens: str = "smooth", axes: str = "xyz", tol: float = 1e-5) -> Report:
    """Describe a segmented sample and squeeze it along each of ``axes``.

    x, y and z are the array's own axes, in that order, so x runs through the slices of a stack.
    """
    if not (0 < voxel < np.inf and 0 < modulus < np.inf):
        raise ValueError(f"voxel size and modulus must be positive, got {voxel:g} and {modulus:g}")
    bone = np.asarray(bone, bool)
    if min(bone.shape) < 4:
        raise ValueError(f"need at least 4 voxels along every axis, got shape {bone.shape}")
    # Slices beyond a multiple of four would not fit the solver. They are cut off the far side.
    bone = bone[tuple(slice(n - n % 4) for n in bone.shape)]
    if not bone.any():
        raise ValueError("no bone in the image")
    kept = largest_component(bone, periodic=False)
    dropped = 1 - kept.sum() / bone.sum()
    th = local_thickness(kept)[kept]
    values, vectors = fabric(kept, periodic=False)
    stiff = {a: compress(kept * modulus, axis="xyz".index(a), tol=tol, platens=platens).apparent_modulus for a in axes}
    size = tuple(float(n * voxel) for n in kept.shape)
    main = vectors[:, 0] * np.sign(vectors[np.argmax(np.abs(vectors[:, 0])), 0])
    return Report(size, voxel, float(kept.mean()), float(th.mean() * voxel), float(th.std() * voxel), float(local_thickness(~kept)[~kept].mean() * voxel),
                  connectivity(kept) / float(np.prod(size)), float(values[2] / values[0]), tuple(float(x) for x in main), stiff, modulus, platens, float(dropped))  # fmt: skip


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="osteogrid", description="Morphology and stiffness of a trabecular bone scan.")
    p.add_argument("scan", help=".npy, multi-page TIFF, or a folder of TIFF slices")
    p.add_argument("--voxel", type=float, required=True, help="voxel size in mm")
    p.add_argument("--threshold", type=float, help="grey value above which a voxel is bone (default: Otsu's)")
    p.add_argument("--smooth", type=float, default=0.0, help="Gaussian blur before the threshold, in voxels")
    p.add_argument("--coarsen", type=int, default=1, help="average blocks of this many voxels, to save time")
    p.add_argument("--modulus", type=float, default=18_000.0, help="Young's modulus of the tissue, MPa")
    p.add_argument("--platens", choices=("smooth", "glued", "glued below"), default="smooth")
    p.add_argument("--axes", default="xyz", help="directions to squeeze, such as z or xyz")
    p.add_argument("--json", action="store_true", help="print machine-readable output")
    a = p.parse_args(argv)
    if not a.axes or set(a.axes) - set("xyz"):
        p.error("--axes takes the letters x, y and z")
    if not 0 < a.voxel < np.inf or not 0 < a.modulus < np.inf:
        p.error("--voxel and --modulus must be positive")
    if a.coarsen < 1:
        p.error("--coarsen must be 1 or more")
    if not 0 <= a.smooth < np.inf:
        p.error("--smooth cannot be negative")
    image = read(a.scan).astype(np.float32)
    if a.smooth:
        from scipy.ndimage import gaussian_filter

        image = gaussian_filter(image, a.smooth, mode="nearest")
    if a.coarsen > 1:
        c = a.coarsen
        image = image[tuple(slice(n - n % c) for n in image.shape)]
        image = image.reshape(image.shape[0] // c, c, image.shape[1] // c, c, image.shape[2] // c, c).mean((1, 3, 5))
    level = otsu(image) if a.threshold is None else a.threshold
    r = analyse(image > level, a.voxel * a.coarsen, a.modulus, a.platens, a.axes)
    print(json.dumps({**asdict(r), "threshold": level}, indent=1) if a.json else f"threshold  {level:.4g}\n{r}")
