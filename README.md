# Asthi

[![Tests](https://github.com/hemu171/Asthi/actions/workflows/test.yml/badge.svg)](https://github.com/hemu171/Asthi/actions/workflows/test.yml) ![Licence: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/licence-PolyForm%20Noncommercial%201.0.0-blue)

**Finite elements on bone images, and a model of bone changing shape to carry its load.**

A micro-CT scan of trabecular bone is a few hundred million voxels. Turning that into a stiffness matrix usually means a cluster: assembling the matrix alone would need tens of gigabytes. Asthi never assembles it. Every voxel is the same little brick, so one 24 × 24 matrix describes them all, and a geometric multigrid solves the whole image in a few dozen iterations on a laptop.

That makes a second thing possible. If one stiffness solve takes a second, you can do a few hundred of them and let the bone rebuild itself between solves: resorb where it is idle, lay down where it is strained. That is the mechanostat, and this is what it does to a random sponge.

![Three slices: a random sponge, the same block aligned into vertical struts, and after the load turns](docs/slices.png)

## What the model does with a load

![Bone fraction, anisotropy, stiffness and trabecular angle against remodelling step](docs/adaptation.png)

Starting from an isotropic sponge at 35 % bone, under a vertical load three times stronger than the two sideways loads:

- **It throws away more than half the bone** (35 % to 15 %) and comes out **stiffer along the load** (1090 to 1350 MPa) and **half as stiff across it** (1140 to 570 MPa). Nobody told it which way to point; the load did.
- **The trabeculae line up with the load within 1 degree**, from 62 degrees away at the start.
- **Then the load turns 40 degrees, and the struts do not follow it.** Over a hundred more steps the main axis moves only 4 degrees. What changes instead is the bracing: stiffness across the old axis climbs straight back from 570 to 1220 MPa. The block answers a new load by propping up what it already has, not by rebuilding.

That last point is a model result, not a measurement, and it depends on things I did not calibrate — see the limits below. It is the kind of question this code exists to ask.

## Use it

```sh
pip install git+https://github.com/hemu171/Asthi
```

```python
import numpy as np
from asthi import PeriodicCell, compress, fabric

image = np.load("scan.npy")                 # 0 for marrow, Young's modulus for bone, in MPa
stiffness, _ = PeriodicCell(image).stiffness()   # the apparent 6 x 6 matrix of the cube
print(1 / np.linalg.inv(stiffness)[2, 2])   # apparent modulus along z

test = compress(image, axis=2)              # the laboratory test: smooth platens, free sides
print(test.apparent_modulus, test.failure_strain(modulus=10_000))

values, vectors = fabric(image > 0)         # which way the trabeculae run
```

Letting it remodel:

```python
from asthi import Bone, Mechanostat

bone = Bone(density, loads=[([0, 0, -1.5, 0, 0, 0], 1.0), ([-0.45, 0, 0, 0, 0, 0], 1.0)],
            rule=Mechanostat(setpoint=2.5e-3, lazy=0.1, reach=1.5))
for _ in range(60):
    record = bone.step()
    print(record.volume_fraction, record.anisotropy)
```

Stresses are in MPa in Voigt order, each with how many cycles it gets relative to the others. `examples/turn_the_load.py` is the run above.

## How it works

- **Matrix-free.** `K u` is computed brick by brick with one shared element matrix. Memory is six doubles per voxel, not a sparse matrix: a 256³ image needs about 400 MB.
- **Multigrid, built the right way.** Coarse grids use Galerkin operators, `P' K P`, kept as one 24 × 24 matrix per coarse brick. Averaging the moduli instead would make a thin strut look like a weak continuum and the coarse grids would stop helping. Iteration counts hold steady as the image grows: 16 at 16³, 15 at 64³ for the same structure.
- **Periodic.** The cube repeats in every direction, which is what you want for a stiffness matrix. `compress` builds the laboratory test out of it instead, by mirroring the sample so the platens become symmetry planes and leaving a gap so the sides are free.
- **Surfaces only.** Bone is added and removed at surfaces, by moving them along the sign of the stimulus with an upwind gradient. Nothing appears in the middle of the marrow.
- The hot loops are Numba, threaded over slabs so no two threads touch the same node.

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
| Multigrid iterations against resolution, 16³ to 64³ | no growth |

## Limits

- **The mechanostat is not calibrated.** The setpoint, the lazy zone and the sensing distance are mine, not fitted to anything. They set how fast and how far the structure moves, and the reorientation result above is sensitive to them: in a smaller run, a narrower lazy zone made the structure *less* able to follow the turned load, not more. Treat the adaptation as a demonstration of the mechanism, not a prediction.
- Tissue is linear elastic and isotropic, one modulus for all of it. Real bone is anisotropic at tissue level and damages.
- Grey voxels are treated as a weaker solid in proportion to density. Below 0.05 they are holes, so a dissolving strut vanishes rather than thinning to a film.
- Loads are static stresses with cycle weights. Nothing here knows about fatigue, remodelling rate per bone surface, or the cells.
- `compress` applies a uniform strain to the mirrored cell, so it is a frictionless platen test. A real test has friction at the platens and end artefacts.

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE): free for research, teaching and personal use. See [COMMERCIAL.md](COMMERCIAL.md) for company use.
