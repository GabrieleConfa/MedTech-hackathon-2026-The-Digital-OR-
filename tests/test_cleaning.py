"""Tests for digital_or.cleaning on a small synthetic 3DGS file."""

import numpy as np

from digital_or.cleaning import CleanParams, clean, read_gaussian_ply, write_gaussian_ply

PROPS = ["x", "y", "z", "f_dc_0", "opacity", "scale_0", "scale_1", "scale_2",
         "rot_0", "rot_1", "rot_2", "rot_3"]


def _make_ply(tmp_path, n=2000, seed=0):
    """Two dense slabs of solid, small Gaussians (x in 0..0.3 and 0.7..1) inside a unit cube,
    plus a few known bad ones at the end."""
    rng = np.random.default_rng(seed)
    v = np.zeros(n + 4, dtype=[(p, "<f4") for p in PROPS])
    v["x"][:n], v["y"][:n], v["z"][:n] = rng.random((3, n))
    v["x"][:n] = np.where(v["x"][:n] < 0.5, v["x"][:n] * 0.6, 0.4 + v["x"][:n] * 0.6)
    v["opacity"] = 5.0  # sigmoid(5) ~ 0.99
    v["scale_0"] = v["scale_1"] = v["scale_2"] = np.log(0.01)
    v["rot_0"] = 1.0
    v[n]["opacity"] = -6.0  # nearly transparent
    v[n + 1]["scale_0"] = np.log(5.0)  # huge
    v[n + 2]["x"] = 100.0  # far floater
    v[n + 3]["x"], v[n + 3]["y"], v[n + 3]["z"] = 0.5, 0.5, 0.5  # isolated, in the gap
    path = tmp_path / "scene.ply"
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(v)}"]
    header += [f"property float {p}" for p in PROPS] + ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        v.tofile(f)
    return path, n


def test_round_trip(tmp_path):
    path, n = _make_ply(tmp_path)
    ply = read_gaussian_ply(path)
    out = tmp_path / "copy.ply"
    write_gaussian_ply(ply, out)
    again = read_gaussian_ply(out)
    assert again.count == n + 4
    assert again.vertices.tobytes() == ply.vertices.tobytes()


def test_each_filter_removes_its_bad_gaussian(tmp_path):
    path, n = _make_ply(tmp_path)
    ply = read_gaussian_ply(path)
    cleaned, report = clean(ply, CleanParams(max_scale_percentile=99.9))
    assert report.removed["opacity"] == 1
    assert report.removed["scale"] >= 1
    assert report.removed["box"] == 1
    assert report.removed["isolated"] >= 1
    kept_x = cleaned.vertices["x"]
    assert 100.0 not in kept_x and np.float32(0.5) not in kept_x
    # The solid slabs themselves must survive almost entirely.
    assert cleaned.count >= 0.97 * n


def test_filters_can_be_switched_off(tmp_path):
    path, n = _make_ply(tmp_path)
    ply = read_gaussian_ply(path)
    off = CleanParams(min_opacity=None, max_scale_percentile=None, box_margin=None,
                      sor_neighbors=None)
    cleaned, report = clean(ply, off)
    assert cleaned.count == n + 4
    assert sum(report.removed.values()) == 0
