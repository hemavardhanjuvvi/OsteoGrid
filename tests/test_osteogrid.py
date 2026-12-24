# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import gc
import itertools
import json
import os
import sys
import tracemalloc
import weakref
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from osteogrid import (
    Bone,
    Mechanostat,
    PeriodicCell,
    analyse,
    angle_between,
    compress,
    connectivity,
    fabric,
    largest_component,
    local_thickness,
    rotate_stress,
)
from osteogrid.fem import NODES, element_matrices, isotropic
from osteogrid.remodel import sharpen
from osteogrid.scan import main, otsu, read

RNG = np.random.default_rng(0)


def gyroid(n, fraction, periods=1):
    x = 2 * np.pi * periods * np.arange(n) / n
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    g = np.sin(X) * np.cos(Y) + np.sin(Y) * np.cos(Z) + np.sin(Z) * np.cos(X)
    return (g > np.quantile(g, 1 - fraction)).astype(float)


def assembled_stiffness(e, nu):
    """The same problem by brute force: assemble, pin one node, solve directly."""
    ke, fe, _ = element_matrices(nu)
    idx = np.arange(e.size).reshape(e.shape)
    el = np.stack([np.roll(idx, tuple(-n), (0, 1, 2)).ravel() for n in NODES], 1)
    dof = (3 * el[:, :, None] + np.arange(3)).reshape(len(el), 24)
    k = sp.coo_matrix(((e.ravel()[:, None, None] * ke).ravel(),
                       (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel()))).tocsc()  # fmt: skip
    f = np.zeros((3 * e.size, 6))
    np.add.at(f, dof, e.ravel()[:, None, None] * fe)
    u = np.zeros_like(f)
    u[3:] = spla.splu(k[3:, 3:]).solve(-f[3:])
    return isotropic(nu) * e.mean() + (u.T @ f) / e.size


def test_against_assembled_direct_solver():
    e = 1 + 9 * RNG.random((8, 6, 4))
    c, _ = PeriodicCell(e, 0.25).stiffness(tol=1e-10)
    assert c == pytest.approx(assembled_stiffness(e, 0.25), rel=1e-8, abs=1e-8)


def test_uniform_material_is_exact():
    c, us = PeriodicCell(np.full((8, 8, 8), 7.0), 0.3).stiffness()
    assert c == pytest.approx(7 * isotropic(0.3))
    assert all(np.abs(u).max() < 1e-12 for u in us)


def test_laminate_matches_backus():
    """Layers of two materials have an exact solution that trilinear bricks can represent."""
    e = np.ones((8, 8, 8))
    e[:, :, ::2] = 20.0
    nu = 0.3
    c, _ = PeriodicCell(e, nu).stiffness(tol=1e-10)
    lam = np.array([1.0, 20.0]) * nu / ((1 + nu) * (1 - 2 * nu))
    mu = np.array([1.0, 20.0]) / (2 * (1 + nu))
    p = lam + 2 * mu
    c33 = 1 / np.mean(1 / p)
    c13 = c33 * np.mean(lam / p)
    c11 = np.mean(4 * mu * (lam + mu) / p) + c33 * np.mean(lam / p) ** 2
    assert c[2, 2] == pytest.approx(c33) and c[0, 2] == pytest.approx(c13) and c[0, 0] == pytest.approx(c11)
    assert c[3, 3] == pytest.approx(1 / np.mean(1 / mu)) and c[5, 5] == pytest.approx(mu.mean())


def test_spherical_pore():
    """Mori-Tanaka for round pores: E/E0 = 1 - a phi / (1 + (a - 1) phi).

    It ignores pore-pore interaction, so the comparison is only fair while the pores are dilute;
    by 13 % porosity the periodic array here is already 8 % stiffer than the estimate.
    """
    n, nu = 48, 0.3
    a = 3 * (1 - nu) * (9 + 5 * nu) / (2 * (7 - 5 * nu))
    x = np.arange(n) - (n - 1) / 2
    r2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    for radius in (6, 10):
        e = (r2 > radius**2).astype(float)
        phi = 1 - e.mean()
        s = np.linalg.inv(PeriodicCell(e, nu).stiffness(tol=1e-6)[0])
        assert 1 - 1 / s[2, 2] == pytest.approx(a * phi / (1 + (a - 1) * phi), rel=0.03)


def test_hashin_shtrikman_upper_bound():
    for f in (0.2, 0.4, 0.6):
        c, _ = PeriodicCell(gyroid(32, f), 0.3).stiffness(tol=1e-5)
        k0, g0 = 1 / (3 * 0.4), 1 / 2.6
        k = c[:3, :3].sum() / 9
        k_max = 4 * k0 * g0 * f / (3 * k0 * (1 - f) + 4 * g0)
        assert 0 < k < k_max


def test_stiffness_is_symmetric_positive_and_rotates_with_the_image():
    e = gyroid(16, 0.4)
    e[:, :4] = 1  # break the cubic symmetry
    c, _ = PeriodicCell(e).stiffness(tol=1e-9)
    assert np.linalg.eigvalsh(c).min() > 0
    r, _ = PeriodicCell(np.moveaxis(e, (0, 1, 2), (1, 2, 0)).copy()).stiffness(tol=1e-9)
    perm = [2, 0, 1, 5, 3, 4]  # x -> y -> z -> x
    assert r[np.ix_([0, 1, 2, 3, 4, 5], range(6))] == pytest.approx(c[np.ix_(perm, perm)], rel=1e-6, abs=1e-8)


def test_energy_balance():
    """Tissue energy must equal the work done by the macroscopic stress (Hill's condition)."""
    cell = PeriodicCell(gyroid(16, 0.35) * 5000.0)
    c, us = cell.stiffness(tol=1e-8)
    eps = RNG.standard_normal(6)
    u = sum(a * b for a, b in zip(eps, us))
    assert cell.energy_density(u, eps).mean() == pytest.approx(eps @ c @ eps / 2)


def test_iterations_do_not_grow_with_resolution():
    its = []
    for n in (16, 32, 64):
        cell = PeriodicCell(gyroid(n, 0.3))
        cell.solve([0, 0, 1, 0, 0, 0])
        its.append(cell.iterations)
    assert its[-1] <= its[0] + 6 and max(its) < 30


def test_cells_are_freed_without_the_garbage_collector():
    gc.disable()
    try:
        cell = PeriodicCell(gyroid(16, 0.3))
        ref = weakref.ref(cell)
        del cell
        assert ref() is None
    finally:
        gc.enable()


def test_bad_images_are_rejected():
    for bad in (np.ones((5, 4, 4)), np.zeros((4, 4, 4)), -np.ones((4, 4, 4)), np.ones((4, 4))):
        with pytest.raises(ValueError):
            PeriodicCell(bad)


# -- compression ---------------------------------------------------------------------------


def test_compressing_a_solid_block_gives_its_modulus():
    r = compress(np.full((10, 12, 8), 12_000.0))
    assert r.apparent_modulus == pytest.approx(12_000, rel=1e-5)
    assert r.energy_density == pytest.approx(6000, rel=1e-4)
    assert r.failure_strain(modulus=12_000) == pytest.approx(0.007, rel=1e-4)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_compressing_struts_scales_with_area(axis):
    e = np.zeros((16, 16, 16))
    e[2:6, 3:7] = e[9:13, 8:14] = 1000.0
    r = compress(np.moveaxis(e, 2, axis), axis=axis)
    assert r.apparent_modulus == pytest.approx(1000 * (16 + 24) / 256, rel=1e-5)


# -- morphology ----------------------------------------------------------------------------


def test_fabric_finds_rod_direction():
    n = 32
    X, Y, Z = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    # Rods in the x-z plane at 45 degrees, periodic in the cell.
    f = np.cos(2 * np.pi * 2 * (X - Z) / n) + np.cos(2 * np.pi * 2 * Y / n)
    w, v = fabric((f > 0.8).astype(float))
    assert angle_between(v[:, 0], [1, 0, 1]) < 1
    assert w[0] < 0.02 and w.sum() == pytest.approx(1)


def test_largest_component_is_periodic():
    m = np.zeros((8, 8, 8), bool)
    m[0], m[7, 0, :3], m[4, 4, 4] = True, True, True
    assert largest_component(m).sum() == 64 + 3


# -- remodelling ---------------------------------------------------------------------------


def test_mechanostat_has_a_lazy_zone():
    m = Mechanostat(setpoint=1.0, lazy=0.2, slope=2.0)
    v = m.velocity(np.array([0.0, 0.7, 0.85, 1.0, 1.15, 1.3, 9.0]))
    assert v == pytest.approx([-1, -0.2, 0, 0, 0, 0.2, 1])


def test_rotate_stress():
    s = rotate_stress([0, 0, -1, 0, 0, 0], "y", 90)
    assert s == pytest.approx([-1, 0, 0, 0, 0, 0], abs=1e-12)
    a, b = rotate_stress([3, 1, 2, 0.5, 0.2, 0.1], "x", 30), np.array([3, 1, 2, 0.5, 0.2, 0.1])
    assert a[:3].sum() == pytest.approx(b[:3].sum())
    assert (a[:3] ** 2).sum() + 2 * (a[3:] ** 2).sum() == pytest.approx((b[:3] ** 2).sum() + 2 * (b[3:] ** 2).sum())


def test_a_plate_grows_to_the_predicted_thickness():
    """In a flat plate under in-plane stress s, tissue energy is (s/f)^2 / 2E. Remodelling must stop
    when that reaches the edge of the lazy zone, so the bone fraction is f = s / sqrt(2 E U)."""
    rule = Mechanostat(setpoint=1.25e-3, lazy=0.05)
    for start, edge in ((6, 1.05), (22, 0.95)):
        d = np.zeros((4, 4, 32))
        d[:, :, :start] = 1
        bone = Bone(d, [(np.array([-2.0, 0, 0, 0, 0, 0]), 1.0)], rule=rule, tol=1e-6)
        # A plate cannot carry load across its plane; a faint filler keeps the cell connected.
        bone._modulus_map = lambda b=bone: np.maximum(b.density, 1e-6) * b.modulus
        for _ in range(60):
            bone.step(0.5)
        assert bone.density.mean() == pytest.approx(2.0 / np.sqrt(2 * 10_000 * rule.setpoint * edge), rel=0.03)


def test_remodelling_only_touches_surfaces():
    d = np.zeros((8, 8, 32))
    d[:, :, 4:20] = 1
    bone = Bone(d.copy(), [(np.array([-1.0, 0, 0, 0, 0, 0]), 1.0)])
    bone._modulus_map = lambda: np.maximum(bone.density, 1e-6) * bone.modulus
    bone.step()
    changed = set(np.unique(np.nonzero(np.abs(bone.density - d) > 1e-3)[2]))
    assert changed and changed <= {2, 3, 4, 5, 6, 17, 18, 19, 20, 21}


def test_sharpening_keeps_volume_and_a_thin_surface():
    """Smear a wall by diffusion. Sharpening must bring its surface back to about two voxels."""
    d = np.zeros((8, 8, 32))
    d[:, :, 10:22] = 1
    f = d
    for _ in range(12):
        f = 0.5 * f + 0.25 * (np.roll(f, 1, 2) + np.roll(f, -1, 2))
    g = sharpen(f, sweeps=200)
    width = lambda x: 1 / np.abs(np.diff(x[0, 0])).max()  # noqa: E731  voxels from bone to marrow
    assert g.sum() == pytest.approx(f.sum(), rel=1e-9)
    assert width(f) > 5 and width(g) < 2.7
    assert np.abs(g - d).sum() < np.abs(f - d).sum()


def test_memory_per_voxel():
    e = gyroid(64, 0.3)
    tracemalloc.start()
    cell = PeriodicCell(e)
    cell.solve([0, 0, 1, 0, 0, 0])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak / e.size < 400


def test_even_sizes_only():
    with pytest.raises(ValueError, match="multiple of 4"):
        compress(np.ones((4, 4, 6)))
    for shape in itertools.permutations((8, 4, 12)):
        PeriodicCell(np.ones(shape)).solve([1, 0, 0, 0, 0, 0])


# -- a sample between platens, and a scan from file to report --------------------------------------


def test_gluing_the_ends():
    e = np.full((12, 12, 12), 10.0)
    for how in ("glued", "glued below"):
        # Without Poisson's effect nothing pushes sideways, so glue makes no difference.
        assert compress(e, nu=0.0, tol=1e-8, platens=how).apparent_modulus == pytest.approx(10, rel=1e-3)
    smooth, below, both = (compress(e, nu=0.3, tol=1e-8, platens=p).apparent_modulus for p in ("smooth", "glued below", "glued"))
    confined = 10 * 0.7 / (1.3 * 0.4)
    assert smooth == pytest.approx(10, rel=1e-6) and smooth < below < both < confined
    # The disturbance dies out within about a width, so in a tall column it hardly counts.
    tall = compress(np.full((4, 4, 40), 10.0), nu=0.3, platens="glued").apparent_modulus
    assert 10 < tall < 10.2 < both
    with pytest.raises(ValueError):
        compress(e, platens="sticky")
    with pytest.raises(ValueError):
        compress(np.ones((8, 8, 7)), platens="glued")


def test_glued_column_against_a_direct_solve():
    """Same bricks, assembled and solved with the ends held explicitly. No mirror, no periodic cell, no plates."""
    e = np.zeros((6, 6, 6))
    e[1:5, 1:4, :] = 5 + 5 * np.random.default_rng(3).random((4, 3, 6))
    ke = element_matrices(0.3)[0]
    n = np.array(e.shape) + 1
    idx = np.arange(n.prod()).reshape(n)
    cells = np.argwhere(e > 0)
    dof = np.stack([3 * idx[tuple((cells + o).T)] for o in NODES], 1)[:, :, None] + np.arange(3)
    dof = dof.reshape(len(cells), 24)
    data = e[tuple(cells.T)][:, None, None] * ke
    k = sp.coo_matrix((data.ravel(), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), shape=(3 * idx.size,) * 2).tocsr()
    u, used = np.zeros(3 * idx.size), np.unique(dof)
    top, bottom = idx[:, :, -1].ravel(), idx[:, :, 0].ravel()
    for held, how in (([bottom], "glued below"), ([bottom, top], "glued")):
        fixed = np.unique(np.concatenate([3 * h + c for h in held for c in range(3)] + [3 * top + 2]))
        u[:] = 0
        u[3 * top + 2] = -1.0 * e.shape[2]
        free = np.setdiff1d(used, fixed)
        u[free] = spla.spsolve(k[free][:, free].tocsc(), -(k[free] @ u))
        direct = (u @ (k @ u)) / e.size
        assert compress(e, tol=1e-9, platens=how).apparent_modulus == pytest.approx(direct, rel=3e-4)


def test_local_thickness_of_known_shapes():
    for w in (2, 3, 4, 7, 8):
        plate = np.zeros((32, 20, 20), bool)
        plate[9 : 9 + w] = True
        t = local_thickness(plate)
        assert t[plate] == pytest.approx(w, abs=0.35) and not t[~plate].any()
    x, y, _ = np.indices((40, 40, 16)) - 19.5
    for d in (6, 10, 18):
        rod = np.hypot(x, y) < d / 2
        assert -1.3 < local_thickness(rod)[rod].mean() - d < 0.3
    # Two plates of different thickness: each keeps its own.
    two = np.zeros((40, 16, 16), bool)
    two[5:9], two[20:30] = True, True
    t = local_thickness(two)
    assert t[6].mean() < 4.4 and t[25].mean() > 9.9
    # Across the edge of a periodic image the plate is whole.
    split = np.roll(two, 14, axis=0)
    assert np.roll(local_thickness(split, periodic=True), -14, axis=0) == pytest.approx(local_thickness(two, periodic=True))


def test_connectivity_counts_loops():
    x, y, z = np.indices((40, 40, 40)) - 19.5
    ring = (np.hypot(x, y) - 12) ** 2 + z**2 < 9
    ball = x**2 + y**2 + z**2 < 100
    assert (connectivity(ring), connectivity(ball)) == (1, 0)
    assert connectivity(ring | ((abs(x) < 2) & (abs(z) < 2) & (abs(y) < 12))) == 2  # one strut across makes two loops


def test_report_from_a_file(tmp_path, capsys):
    tifffile = pytest.importorskip("tifffile")
    bone = gyroid(24, 0.3)
    grey = (40 + 150 * bone + 5 * RNG.standard_normal(bone.shape)).astype(np.uint8)
    (tmp_path / "slices").mkdir()
    for i, s in enumerate(grey):
        tifffile.imwrite(tmp_path / "slices" / f"s_{i:03d}.tif", s)
    tifffile.imwrite(tmp_path / "all.tif", grey)
    np.save(tmp_path / "all.npy", grey)
    for name in ("slices", "all.tif", "all.npy"):
        assert (read(tmp_path / name) == grey).all()
    assert ((grey > otsu(grey)) == (bone > 0)).all()
    main([str(tmp_path / "slices"), "--voxel", "0.05", "--axes", "z", "--json"])
    r = json.loads(capsys.readouterr().out)
    direct = analyse(bone > 0, 0.05, axes="z")
    assert r["apparent_modulus"]["z"] == pytest.approx(direct.apparent_modulus["z"], rel=1e-6)
    assert r["volume_fraction"] == pytest.approx(0.3, abs=0.01) and r["size"] == pytest.approx([1.2] * 3)
    assert "BV/TV" in str(direct)


def test_unusable_scans_and_options_are_refused(tmp_path, capsys):
    with pytest.raises(ValueError, match="at least 4 voxels"):
        analyse(np.ones((3, 16, 16)))
    with pytest.raises(ValueError, match="no bone"):
        analyse(np.zeros((8, 8, 8)))
    only_in_the_cut_slice = np.zeros((9, 8, 8))
    only_in_the_cut_slice[8] = 1
    with pytest.raises(ValueError, match="no bone"):
        analyse(only_in_the_cut_slice)
    with pytest.raises(ValueError, match="positive"):
        analyse(np.ones((8, 8, 8)), voxel=-0.02)
    with pytest.raises(ValueError, match="single grey value"):
        otsu(np.full((8, 8, 8), 7))
    np.save(tmp_path / "scan.npy", gyroid(16, 0.4))
    for bad in (["--voxel", "-0.02"], ["--voxel", "0"], ["--voxel", "nan"], ["--voxel", "1", "--coarsen", "0"],
                ["--voxel", "1", "--coarsen", "-2"], ["--voxel", "1", "--smooth", "-1"], ["--voxel", "1", "--modulus", "0"]):  # fmt: skip
        with pytest.raises(SystemExit) as e:
            main([str(tmp_path / "scan.npy"), *bad])
        assert e.value.code == 2 and bad[-2] in capsys.readouterr().err


@pytest.mark.skipif("OSTEOGRID_SCAN" not in os.environ, reason="set OSTEOGRID_SCAN to a folder; examples/real_bone.py fills it")
def test_real_bone_against_calculix():
    sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
    from real_bone import FORCE, SHORTENING, VOXEL, scan, segment

    bone = segment(scan(Path(os.environ["OSTEOGRID_SCAN"])))
    assert bone.sum() == 247_062
    calculix = FORCE / (200 * VOXEL) / SHORTENING
    assert compress(bone * 18_000.0, axis=0, platens="glued below").apparent_modulus == pytest.approx(calculix, rel=1e-3)
