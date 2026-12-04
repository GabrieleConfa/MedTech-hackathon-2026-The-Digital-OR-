"""Clean a trained 3DGS (3D Gaussian Splatting) `.ply`: remove floaters and haze.

Why: plain walls and parts of the room the video saw only briefly come out as clouds of large,
nearly transparent Gaussians. In the first real scene (camera_v3) only about 20 % of the
Gaussians have an opacity above 0.05. Removing the worst of them gives a cleaner image, and
cleaner surfaces for picking and measuring in the Unity viewer.

Filters, applied in this order (each one sees only what the previous ones kept):

1. opacity   - drop Gaussians whose opacity (sigmoid of the stored logit) is below a threshold.
2. scale     - drop Gaussians whose largest axis (exp of the stored log scale) is above a
               percentile of all largest axes (huge, blurry Gaussians).
3. box       - drop Gaussians outside the robust room box (2-98 percentile of the kept centres),
               enlarged by a margin (far floaters).
4. isolated  - statistical outlier removal: drop Gaussians whose mean distance to their k nearest
               neighbours is far above the average (lonely specks inside the room).

Every property of the kept Gaussians is written back unchanged, so the result loads in any
3DGS viewer that loaded the input. Only binary little-endian files with a single `vertex`
element are supported (what 3DGS trainers write).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# PLY scalar type names -> numpy little-endian dtypes.
_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


@dataclass
class GaussianPly:
    """A 3DGS `.ply` held in memory: the header lines and one structured row per Gaussian."""

    header: list[str]
    vertices: np.ndarray  # structured array, one field per PLY property

    @property
    def count(self) -> int:
        return len(self.vertices)

    def positions(self) -> np.ndarray:
        """Gaussian centres as an (N, 3) float64 array."""
        v = self.vertices
        return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)

    def opacities(self) -> np.ndarray:
        """Opacity in 0..1 (the file stores a logit)."""
        logit = self.vertices["opacity"].astype(np.float64)
        return 1.0 / (1.0 + np.exp(-logit))

    def max_scales(self) -> np.ndarray:
        """Largest axis of each Gaussian in scene units (the file stores log scales)."""
        names = [n for n in ("scale_0", "scale_1", "scale_2") if n in self.vertices.dtype.names]
        logs = np.stack([self.vertices[n].astype(np.float64) for n in names], axis=1)
        return np.exp(logs.max(axis=1))


def read_gaussian_ply(path: str | Path) -> GaussianPly:
    """Read a binary little-endian 3DGS `.ply`."""
    with open(path, "rb") as f:
        header: list[str] = []
        props: list[tuple[str, str]] = []
        count = None
        elements = 0
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"{path}: header has no end_header line")
            line = raw.decode("ascii", errors="replace").rstrip("\r\n")
            header.append(line)
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format" and parts[1] != "binary_little_endian":
                raise ValueError(f"{path}: only binary_little_endian is supported, got {parts[1]}")
            if parts[0] == "element":
                elements += 1
                if parts[1] != "vertex" or elements > 1:
                    raise ValueError(f"{path}: only a single 'vertex' element is supported")
                count = int(parts[2])
            elif parts[0] == "property":
                if parts[1] == "list":
                    raise ValueError(f"{path}: list properties are not supported")
                props.append((parts[2], _PLY_TYPES[parts[1]]))
            elif parts[0] == "end_header":
                break
        if count is None:
            raise ValueError(f"{path}: no vertex element")
        dtype = np.dtype(props)
        vertices = np.fromfile(f, dtype=dtype, count=count)
    if len(vertices) != count:
        raise ValueError(f"{path}: expected {count} Gaussians, file holds {len(vertices)}")
    for needed in ("x", "y", "z", "opacity", "scale_0"):
        if needed not in dtype.names:
            raise ValueError(f"{path}: property '{needed}' missing, is this a 3DGS file?")
    return GaussianPly(header=header, vertices=vertices)


def write_gaussian_ply(ply: GaussianPly, path: str | Path) -> None:
    """Write the Gaussians back with the original header (only the vertex count changes)."""
    lines = [
        f"element vertex {ply.count}" if line.startswith("element vertex") else line
        for line in ply.header
    ]
    with open(path, "wb") as f:
        f.write(("\n".join(lines) + "\n").encode("ascii"))
        ply.vertices.tofile(f)


@dataclass
class CleanParams:
    """Thresholds of the four filters. Set a value to None to switch that filter off."""

    min_opacity: float | None = 0.05
    max_scale_percentile: float | None = 99.5
    box_percentile: float = 2.0  # robust box = [p, 100 - p] percentile of the kept centres
    box_margin: float | None = 0.10  # fraction of each box extent added on every side
    sor_neighbors: int | None = 16
    sor_std_ratio: float = 2.0


@dataclass
class CleanReport:
    """What each filter removed, in order, plus the robust box that was used."""

    input_count: int
    removed: dict[str, int] = field(default_factory=dict)
    box_min: np.ndarray | None = None
    box_max: np.ndarray | None = None

    @property
    def kept(self) -> int:
        return self.input_count - sum(self.removed.values())

    def lines(self) -> list[str]:
        out = [f"input Gaussians: {self.input_count:,}"]
        for name, n in self.removed.items():
            pct = 100.0 * n / max(self.input_count, 1)
            out.append(f"  removed by {name:<9}: {n:>9,}  ({pct:5.1f} %)")
        pct = 100.0 * self.kept / max(self.input_count, 1)
        out.append(f"kept Gaussians:  {self.kept:,}  ({pct:.1f} %)")
        if self.box_min is not None:
            out.append(
                f"box used: min {np.round(self.box_min, 2)}  max {np.round(self.box_max, 2)}"
            )
        return out


def clean_mask(ply: GaussianPly, params: CleanParams) -> tuple[np.ndarray, CleanReport]:
    """Return a boolean mask of the Gaussians to keep, and a report of what was removed."""
    keep = np.ones(ply.count, dtype=bool)
    report = CleanReport(input_count=ply.count)

    def apply(name: str, drop: np.ndarray) -> None:
        drop &= keep
        report.removed[name] = int(drop.sum())
        keep[drop] = False

    if params.min_opacity is not None:
        apply("opacity", ply.opacities() < params.min_opacity)

    if params.max_scale_percentile is not None and keep.any():
        scales = ply.max_scales()
        limit = np.percentile(scales[keep], params.max_scale_percentile)
        apply("scale", scales > limit)

    xyz = ply.positions()
    # NaN/inf positions break the KD-tree and the percentiles: always drop them.
    apply("invalid", ~np.isfinite(xyz).all(axis=1))

    if params.box_margin is not None and keep.any():
        p = params.box_percentile
        lo = np.percentile(xyz[keep], p, axis=0)
        hi = np.percentile(xyz[keep], 100.0 - p, axis=0)
        pad = (hi - lo) * params.box_margin
        report.box_min, report.box_max = lo - pad, hi + pad
        inside = ((xyz >= report.box_min) & (xyz <= report.box_max)).all(axis=1)
        apply("box", ~inside)

    if params.sor_neighbors is not None and keep.sum() > params.sor_neighbors + 1:
        from scipy.spatial import cKDTree  # imported here: only this filter needs scipy

        idx = np.flatnonzero(keep)
        pts = xyz[idx]
        # k + 1 because the nearest neighbour of every point is the point itself.
        dist, _ = cKDTree(pts).query(pts, k=params.sor_neighbors + 1, workers=-1)
        mean_d = dist[:, 1:].mean(axis=1)
        limit = mean_d.mean() + params.sor_std_ratio * mean_d.std()
        drop = np.zeros(ply.count, dtype=bool)
        drop[idx[mean_d > limit]] = True
        apply("isolated", drop)

    return keep, report


def clean(ply: GaussianPly, params: CleanParams) -> tuple[GaussianPly, CleanReport]:
    """Apply the filters and return the cleaned Gaussians (a new object) and the report."""
    keep, report = clean_mask(ply, params)
    return GaussianPly(header=list(ply.header), vertices=ply.vertices[keep]), report
