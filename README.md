# OsteoGrid

[![Tests](https://github.com/hemavardhanjuvvi/OsteoGrid/actions/workflows/test.yml/badge.svg)](https://github.com/hemavardhanjuvvi/OsteoGrid/actions/workflows/test.yml) ![Licence: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-blue)

**Finite elements on bone images, and a model of bone changing shape to carry its load.**

A micro-CT scan of trabecular bone can hold a hundred million voxels, and assembling its stiffness matrix would take far more memory than the image. OsteoGrid never assembles it. Every voxel is the same little brick, so one 24 × 24 matrix describes them all, and multigrid does the rest. A 128³ image, two million voxels, is solved in under 1 GB on two cores.

Fast solves make a second thing possible: solve, let the bone change a little, solve again. Bone goes where it is idle and grows where it is strained. That rule is called the mechanostat, and this is what it does to a random sponge. The load turns by 45° a quarter of the way through.

![A block of simulated bone in 3D, thinning out, lining up with a vertical load and then turning with it](docs/bone.gif)

**Turn it yourself: [hemavardhanjuvvi.github.io/OsteoGrid](https://hemavardhanjuvvi.github.io/OsteoGrid/).** The same run in 3D, in your browser.

![A random sponge; the same block with vertical struts; the block after the load turned 45 degrees, with struts along the new load](docs/slices.png)

## What the model does with a load

![Bone fraction, stiffness and grain angle against remodelling step, for three random starts](docs/adaptation.png)

Three different random sponges, 48³ voxels, each at 35 % bone. The main load wanders by 15° either way, as steps do, with weaker loads across it.

- **Half the bone goes and the block gets no weaker along the load.** After 50 steps 19 % bone is left. Stiffness along the load is 1300 to 1340 MPa, up from 1110 to 1280. Across it, stiffness falls by about half.
- **The bone lines up with the load to within 2°** in all three, from wherever they started.
- **When the load turns 45°, the grain follows.** It covers half the angle in 8 to 12 steps, then slows down. After 150 steps it has turned 37° to 43°. The block is now stiffer along the new load (1350 to 1430 MPa) than along the old one (900 to 1000 MPa).

**Correction.** An earlier version of this page said the struts brace themselves and do not turn. That was wrong. It rested on one run with a 40° turn, and the block repeats in all directions, so straight struts can only join up across its edges at certain angles. 40° is not one of them. The box was holding the struts, not the biology. The model now uses 45° and three starts, and each step keeps the bone surface sharp instead of letting it smear.

This is still a model result, not a measurement. See the limits below.

## Use it

```sh
pip install git+https://github.com/hemavardhanjuvvi/OsteoGrid
```

```python
import numpy as np
from osteogrid import PeriodicCell, compress, fabric

image = np.load("scan.npy")                 # 0 for marrow, Young's modulus for bone, in MPa
stiffness, _ = PeriodicCell(image).stiffness()   # the apparent 6 x 6 matrix of the cube
print(1 / np.linalg.inv(stiffness)[2, 2])   # apparent modulus along z

test = compress(image, axis=2)              # the laboratory test: smooth platens, free sides
print(test.apparent_modulus, test.failure_strain(modulus=10_000))

values, vectors = fabric(image > 0)         # which way the trabeculae run
```

Letting it remodel:

```python
from osteogrid import Bone, Mechanostat

bone = Bone(density, loads=[([0, 0, -1.5, 0, 0, 0], 1.0), ([-0.45, 0, 0, 0, 0, 0], 1.0)],
            rule=Mechanostat(setpoint=2.5e-3, lazy=0.1, reach=1.5))
for _ in range(60):
    record = bone.step()
    print(record.volume_fraction, record.anisotropy)
```

Stresses are in MPa in Voigt order, each with how many cycles it gets relative to the others. `examples/turn_the_load.py` is the run above.

## How it works

- **Matrix-free.** `K u` is computed brick by brick with one shared element matrix. A solve needs less than 400 bytes per voxel at its peak, and a test holds it to that. By that measure a 256³ image needs about 6 GB; I have run up to 128³.
- **Multigrid, built the right way.** Coarse grids use Galerkin operators, `P' K P`. Averaging the moduli instead would make a thin strut look like a weak continuum, and the coarse grids would stop helping. The smoother is a Chebyshev polynomial, and the coarsest grid is solved exactly.
- **Periodic.** The cube repeats in every direction, which is what you want for a stiffness matrix. `compress` builds the laboratory test out of it instead, by mirroring the sample so the platens become symmetry planes and leaving a gap so the sides are free.
- **Surfaces only.** Bone is added and removed at surfaces, by moving them with an upwind gradient. Nothing appears in the middle of the marrow. After each move the surface is sharpened back to about two voxels without changing the amount of bone.
- The hot loops are Numba, threaded over slabs so no two threads touch the same node.

One load, solved to 10⁻⁶ on two cores of a 2.3 GHz Xeon, at 25 % bone:

| Image | Smooth sheets, the same shape in finer voxels | Struts 2 to 3 voxels thick |
|---|---|---|
| 32³ | 11 iterations, 0.2 s | 19 iterations, 0.3 s |
| 64³ | 10 iterations, 1.5 s | 40 iterations, 5 s |
| 128³ | 9 iterations, 9 s | 50 iterations, 56 s |

The right-hand column is the hard case, because a strut two voxels thick disappears on the coarse grids.

## What the tests check

| Check | Agreement |
|---|---|
| Stiffness against assembling the whole matrix and solving it directly | 10⁻⁸ |
| A layered material against the exact Backus average (all five constants) | exact to solver tolerance |
| A cube with a spherical pore against Mori-Tanaka | 3 % |
| Porous structures against the Hashin-Shtrikman upper bound | never exceeded |
| Tissue energy against work done by the macroscopic stress (Hill's condition) | 10⁻⁹ |
| Stiffness rotates when the image is rotated | 10⁻⁶ |
| A plate under in-plane load grows to the thickness the mechanostat implies | 3 % |
| Multigrid iterations for one shape in finer voxels, 16³ to 64³ | no growth |
| Sharpening a smeared surface | volume kept to 10⁻⁹ |
| Peak memory of a solve | under 400 bytes per voxel |

## Limits

- **The mechanostat is not calibrated.** The setpoint, the lazy zone and the sensing distance are mine, not fitted to anything. They set how fast and how far the structure moves. A step is not a number of days.
- **The block is small.** At 48³ it holds only a few plates and struts, some just one or two voxels thick, and those look dotted in the slices. The evenly spaced small holes in the plates, plain to see in 3D, come from the voxel grid and the sensing distance of 1.5 voxels, not from biology. Because it repeats, it still favours struts that can join up across its edges. Do not read the last few degrees of the grain angle as biology.
- Tissue is linear elastic and isotropic, one modulus for all of it. Real bone is anisotropic at tissue level and damages.
- Grey voxels are treated as a weaker solid in proportion to density. Below 0.05 they are holes, so a dissolving strut vanishes rather than thinning to a film.
- Loads are static stresses with cycle weights. Nothing here knows about fatigue, remodelling rate per bone surface, or the cells.
- `compress` applies a uniform strain to the mirrored cell, so it is a frictionless platen test. A real test has friction at the platens and end artefacts.

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE): free for research, teaching and personal use. See [COMMERCIAL.md](COMMERCIAL.md) for company use.
