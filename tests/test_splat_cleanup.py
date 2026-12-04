"""Tests for tools/splat_cleanup: the CPU cleaner deletes the right Gaussians and nothing else.

A small synthetic splat: a dense plane (the "room"), a few isolated specks, a small far blob,
one NaN row and one nearly transparent row. The tests check each filter, the protect box,
and that the writer + verifier keep kept rows bit-identical (and catch a changed row).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "splat_cleanup"
sys.path.insert(0, str(TOOLS))

import clean_cpu
import plyio

# gsplat property order (positions, colour, SH rest omitted for size, opacity, scale, rot).
NAMES = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
         "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def make_splat(path):
    """Write the synthetic splat; returns the indices of each special group."""
    rng = np.random.default_rng(0)
    g = np.linspace(0, 1, 60)
    plane = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)              # 3,600 points
    xyz = np.column_stack([plane[:, 0], np.zeros(len(plane)), plane[:, 1]])
    specks = np.array([[0.5, 0.6, 0.5], [0.2, -0.5, 0.8], [0.9, 0.7, 0.1]])
    blob = rng.normal([3.0, 3.0, 3.0], 0.002, (10, 3))                   # tiny far cluster
    xyz = np.vstack([xyz, specks, blob, [[0.5, 0.0, 0.5]], [[0.4, 0.0, 0.4]]])
    n = len(xyz)
    data = np.zeros(n, dtype=[(name, "<f4") for name in NAMES])
    data["x"], data["y"], data["z"] = xyz.T
    data["opacity"] = 3.0                         # logit -> opacity 0.95
    data["scale_0"] = data["scale_1"] = data["scale_2"] = np.log(0.005)
    data["rot_0"] = 1.0
    i_nan, i_faint = n - 2, n - 1
    data["f_dc_0"][i_nan] = np.nan
    data["opacity"][i_faint] = -8.0               # logit -> opacity 0.0003
    PlyData([PlyElement.describe(data, "vertex")], byte_order="<",
            comments=["synthetic"]).write(str(path))
    n_plane = len(plane)
    return {"specks": np.arange(n_plane, n_plane + 3),
            "blob": np.arange(n_plane + 3, n_plane + 13), "nan": i_nan, "faint": i_faint}


@pytest.fixture()
def splat(tmp_path):
    path = tmp_path / "in.ply"
    groups = make_splat(path)
    ply, vertices = plyio.read_splat(path)
    return path, ply, vertices, groups


def params(**over):
    """Absolute parameters for the synthetic scene (plane spacing ~0.017)."""
    p = dict(clean_cpu.PRESETS["default"], fog=False, outlier_k=8, outlier_std=3.0,
             cluster_radius=0.05, min_cluster_size=20)
    p.update(over)
    return p


def test_filters_remove_each_junk_group(splat):
    _, _, vertices, groups = splat
    keep, report = clean_cpu.clean(vertices, params(), log=lambda *_: None)
    assert not keep[groups["nan"]] and report["removed"]["nan"] == 1
    assert not keep[groups["faint"]] and report["removed"]["opacity"] == 1
    assert not keep[groups["specks"]].any()       # isolated specks: outliers
    assert not keep[groups["blob"]].any()         # 10-point far blob: below min_cluster_size
    assert keep[:3600].all()                      # the dense plane survives untouched


def test_protect_box_spares_everything_but_nan(splat):
    _, _, vertices, groups = splat
    box = (np.array([0.0, 0.5, 0.0]), np.array([1.0, 0.8, 1.0]))   # around specks 0 and 2
    keep, report = clean_cpu.clean(vertices, params(), protect_boxes=[box],
                                   log=lambda *_: None)
    assert keep[groups["specks"][[0, 2]]].all()
    assert not keep[groups["specks"][1]]
    assert report["protected"] == 2


def test_written_rows_are_bit_identical_and_verified(splat, tmp_path):
    path, ply, vertices, _ = splat
    keep, _ = clean_cpu.clean(vertices, params(), log=lambda *_: None)
    out = tmp_path / "out.ply"
    plyio.write_subset(ply, vertices, keep, out)
    out_ply, cleaned = plyio.read_splat(out)
    assert cleaned.dtype == vertices.dtype and list(out_ply.comments) == ["synthetic"]
    index = plyio.match_rows(vertices, cleaned, plyio.property_names(vertices))
    assert np.array_equal(index, np.nonzero(keep)[0])
    # A single changed bit (here: x of one row) must be caught.
    tampered = cleaned.copy()
    tampered["x"][5] = np.nextafter(tampered["x"][5], np.float32(10))
    assert (plyio.match_rows(vertices, tampered, plyio.property_names(vertices)) < 0).sum() == 1
    with pytest.raises(FileExistsError):          # never overwrites (e.g. the input)
        plyio.write_subset(ply, vertices, keep, path)
