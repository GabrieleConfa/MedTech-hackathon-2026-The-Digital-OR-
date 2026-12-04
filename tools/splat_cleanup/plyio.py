"""Shared PLY helpers for the splat cleanup tools (numpy + plyfile only).

What:  read a 3DGS (3D Gaussian Splatting) PLY, decode the stored values into physical ones,
       write a subset of its rows with exactly the input's layout, and match the rows of one
       splat to the rows of another bit for bit.
Why:   the cleanup may ONLY delete Gaussians. Robot detection projects this splat with the
       COLMAP camera poses and the Unity measurements depend on its coordinates, so every kept
       Gaussian must keep every bit of every property, and the property order must stay
       the same. Keeping all reading/writing/matching in one module means every tool (CPU
       cleaner, SplatTransform wrapper, verifier) follows the same rules.
How it connects: imported by clean_cpu.py, restore_rows.py, inspect_splat.py and
       verify_and_report.py. Keep it free of anything beyond numpy and plyfile, because
       clean_cpu.py must run with numpy, scipy and plyfile only.

Storage conventions of the standard 3DGS PLY layout (as written by gsplat / INRIA):
  * opacity is stored as a LOGIT (the value BEFORE the sigmoid). The real opacity in [0, 1] is
    sigmoid(stored). Every opacity threshold in these tools is applied AFTER the sigmoid.
  * scale_0..2 are stored as natural LOGARITHMS of the Gaussian's standard deviations along its
    axes. The real size is exp(stored). Every size threshold is applied after the exp.
  * f_dc_0..2 are the degree-0 spherical-harmonics coefficients; the base colour is
    0.5 + SH_C0 * f_dc. f_rest_* are the higher SH bands (45 values for degree 3).
  * rot_0..3 is an unnormalised quaternion (w, x, y, z).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

# Degree-0 spherical-harmonics constant: 1 / (2 * sqrt(pi)). Converts f_dc to a base colour.
SH_C0 = 0.28209479177387814


def read_splat(path):
    """Read a 3DGS PLY.

    Returns (ply, vertices): the PlyData object (for the header: comments, format) and the
    structured numpy array of the single `vertex` element, in file row order.
    Refuses anything that is not one binary little-endian `vertex` element of scalar
    properties, because that is what the writer below can reproduce exactly.
    """
    ply = PlyData.read(str(path))
    if [el.name for el in ply.elements] != ["vertex"]:
        raise ValueError(f"{path}: expected a single 'vertex' element, got "
                         f"{[el.name for el in ply.elements]}")
    if ply.text or ply.byte_order not in ("<", "="):
        raise ValueError(f"{path}: only binary little-endian PLY is supported")
    vertices = ply["vertex"].data
    if any(vertices.dtype[name].shape for name in vertices.dtype.names):
        raise ValueError(f"{path}: list properties are not supported")
    return ply, vertices


def property_names(vertices):
    """Property names in file order (the order the rows are laid out in)."""
    return list(vertices.dtype.names)


def sh_degree(vertices):
    """Spherical-harmonics degree from the number of f_rest_* properties.

    Degree d has (d + 1)^2 coefficients per colour channel; one of them is f_dc, the rest are
    f_rest: 3 * ((d + 1)^2 - 1) values in total (0, 9, 24, 45 for d = 0..3).
    """
    rest = sum(1 for n in vertices.dtype.names if n.startswith("f_rest_"))
    per_channel = rest // 3 + 1
    degree = round(np.sqrt(per_channel)) - 1
    return degree if (degree + 1) ** 2 == per_channel else None


def sigmoid(x):
    """Numerically stable logistic function (stored opacity logit -> opacity in [0, 1])."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def positions(vertices):
    """Gaussian centres, (n, 3) float64, in the splat's own coordinate frame."""
    return np.stack([vertices[a].astype(np.float64) for a in ("x", "y", "z")], axis=1)


def opacities(vertices):
    """Real opacity in [0, 1]: the stored value is a logit, so apply the sigmoid first."""
    return sigmoid(vertices["opacity"])


def scales(vertices):
    """Real standard deviations per axis, (n, 3): the stored values are logs, so exp them."""
    return np.exp(np.stack([vertices[f"scale_{i}"].astype(np.float64) for i in range(3)], axis=1))


def base_colors(vertices):
    """Base (view-independent) RGB colour in [0, 1] from the degree-0 SH coefficients."""
    dc = np.stack([vertices[f"f_dc_{i}"].astype(np.float64) for i in range(3)], axis=1)
    return np.clip(0.5 + SH_C0 * dc, 0.0, 1.0)


def finite_rows(vertices):
    """True for rows whose every property is a finite number (no NaN, no +/-Inf)."""
    ok = np.ones(len(vertices), dtype=bool)
    for name in vertices.dtype.names:
        column = vertices[name]
        if np.issubdtype(column.dtype, np.floating):
            ok &= np.isfinite(column)
    return ok


def write_subset(ply, vertices, keep, out_path):
    """Write the rows selected by `keep` (bool mask or ascending indices) to `out_path`.

    The output has the same properties, dtypes, property order, header comments and
    binary little-endian format as the input; the rows are copied unchanged and stay in their
    original relative order. Nothing is translated, rotated, rescaled or re-encoded.
    Refuses to overwrite an existing file (the input must never be overwritten by accident).
    """
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; refusing to overwrite it")
    keep = np.asarray(keep)
    if keep.dtype != bool and np.any(np.diff(keep) <= 0):
        raise ValueError("keep indices must be strictly ascending (row order is preserved)")
    subset = np.ascontiguousarray(vertices[keep])  # a copy with the input's exact dtype
    element = PlyElement.describe(subset, "vertex")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([element], text=False, byte_order="<",
            comments=list(ply.comments), obj_info=list(ply.obj_info)).write(str(out_path))
    return len(subset)


def _bits(column):
    """Raw bit pattern of a column as unsigned integers (so -0.0 != 0.0 and NaN == NaN)."""
    kind = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[column.dtype.itemsize]
    return np.ascontiguousarray(column).view(kind).astype(np.uint64)


def row_hashes(vertices, names):
    """64-bit hash of the raw bits of the given columns, one per row.

    Used only to FIND candidate matches quickly; every match is then confirmed by comparing
    the actual bits, so a hash collision can never let a changed row pass.
    """
    h = np.full(len(vertices), 1469598103934665603, dtype=np.uint64)  # FNV-1a offset basis
    prime = np.uint64(1099511628211)
    with np.errstate(over="ignore"):  # wrapping uint64 arithmetic is intended here
        for name in names:
            h = (h ^ _bits(vertices[name])) * prime
            h ^= h >> np.uint64(29)  # mix high bits down so similar floats spread out
    return h


def match_rows(source, target, names):
    """For every row of `target`, find a row of `source` with bit-identical `names` columns.

    Returns an int64 array: the source index of each target row, or -1 when there is none.
    Each source row is used at most once (exact duplicates are paired in order), so a target
    with more copies of a row than the source has gets -1 for the extra copies: those would be
    NEW Gaussians, which a pure deletion can never produce.
    """
    hs, ht = row_hashes(source, names), row_hashes(target, names)
    # Sort both sides by (hash, original index); equal-hash groups are then paired in order.
    s_order = np.lexsort((np.arange(len(hs)), hs))
    t_order = np.lexsort((np.arange(len(ht)), ht))
    hs_sorted, ht_sorted = hs[s_order], ht[t_order]
    # Rank of each target row inside its group of equal hashes (0 for the first, 1, 2, ...).
    t_first = np.searchsorted(ht_sorted, ht_sorted, side="left")
    rank = np.arange(len(ht_sorted)) - t_first
    s_first = np.searchsorted(hs_sorted, ht_sorted, side="left")
    s_count = np.searchsorted(hs_sorted, ht_sorted, side="right") - s_first
    found = rank < s_count
    result = np.full(len(ht), -1, dtype=np.int64)
    result[t_order[found]] = s_order[s_first[found] + rank[found]]
    # Confirm with the real bits: a hash collision becomes "no match", never a false match.
    ok = result >= 0
    for name in names:
        idx = np.nonzero(ok)[0]
        same = _bits(source[name])[result[idx]] == _bits(target[name])[idx]
        ok[idx[~same]] = False
    result[~ok] = -1
    return result
