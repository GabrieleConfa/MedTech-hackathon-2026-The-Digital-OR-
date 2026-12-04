"""Clean a trained 3DGS splat on the CPU: delete floaters and junk Gaussians, change nothing else.

What:  removes, in this order (each filter only sees what the previous ones kept):
         1. nan       - Gaussians with a NaN or Inf in any property.
         2. opacity   - Gaussians whose real opacity (sigmoid of the stored logit) is below
                        --min-opacity.
         3. fog       - optional: very large AND very transparent Gaussians (haze, "fog"
                        floaters): largest axis (exp of the stored log scale) above --fog-scale
                        and opacity below --fog-opacity.
         4. outliers  - statistical outlier removal: for every centre, the mean distance to its
                        k nearest neighbours (scipy KD-tree); drop those beyond
                        mean + n * standard deviation of that distance.
         5. clusters  - small disconnected groups: connected components of the centres, with
                        an edge between two centres closer than --cluster-radius; components
                        smaller than --min-cluster-size are dropped.
         6. crop      - optional, off by default: drop centres outside --crop-box.
       --protect-box / --protect-object mark regions (e.g. the robot) whose Gaussians are only
       ever removed by the NaN filter: thin real structures (robot links, cables, edges) look
       like outliers to filters 2-6, so inside a protected box those filters are skipped.
Why:   floaters spoil the view in Unity and create false minimum distances for the clearance
       readout. The cleanup must ONLY delete Gaussians: the robot detection projects this splat
       with the COLMAP poses and the Unity measurements depend on its coordinates. So every kept
       row is copied bit for bit, in its original order, with the same properties, dtypes and
       property order (see plyio.write_subset). verify_and_report.py checks this independently.
How it connects: input = a gsplat PLY (read-only); output = <out>/<name>_cpu_<preset>.ply plus
       result.json (counts per filter, parameters) and kept_indices.npy (row of the input for
       every output row: use it to carry per-Gaussian labels, e.g. the SAM highlights, over to
       the cleaned file with labels[kept_indices]).
Dependencies: numpy, scipy, plyfile only. No GPU or CUDA needed.

Units: distances are in the splat's own units. Radius-like defaults are given as fractions of
the scene size (the diagonal of the 1-99 percentile box of centres with opacity >= 0.1), so
the presets work for metric and non-metric reconstructions alike; result.json records the
absolute values that were used. Explicit absolute values can be passed instead.

Usage:
  .venv/Scripts/python.exe tools/splat_cleanup/clean_cpu.py --input <in.ply> \
      --out outputs/splat_cleanup/<run-id>/cpu_default --preset default \
      [--protect-object outputs/seg_aruco/highlights/highlights.json:robot_arm]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plyio

# Preset parameters. *_frac values are fractions of the scene diagonal (see module docstring).
# gentle: removes only what is clearly junk. aggressive: cleaner image, higher risk of eating
# thin real structures (use --protect-box for the robot).
PRESETS = {
    "gentle": {
        "min_opacity": 0.005,     # ~2 % of an MCMC splat; invisible Gaussians only
        "fog": False,
        "fog_scale_frac": 0.02, "fog_opacity": 0.05,
        "outlier_k": 16, "outlier_std": 4.0,
        "cluster_radius_frac": 0.01, "min_cluster_size": 20,
    },
    "default": {
        "min_opacity": 0.01,
        "fog": True,
        "fog_scale_frac": 0.02, "fog_opacity": 0.05,   # >= ~20 cm wide and nearly invisible
        "outlier_k": 16, "outlier_std": 3.0,
        "cluster_radius_frac": 0.006, "min_cluster_size": 50,
    },
    "aggressive": {
        "min_opacity": 0.02,
        "fog": True,
        "fog_scale_frac": 0.01, "fog_opacity": 0.1,
        "outlier_k": 16, "outlier_std": 2.0,
        "cluster_radius_frac": 0.004, "min_cluster_size": 200,
    },
}

# The cluster graph links each centre to at most this many neighbours within the radius. This
# bounds memory (n * K edges) on a laptop; on dense surfaces the neighbourhoods overlap, so the
# components match those of the full radius graph except for very thin bridges.
CLUSTER_MAX_NEIGHBOURS = 16


def parse_box(text):
    """'x,y,z,X,Y,Z' -> (min corner, max corner) as float64 arrays; corners may be in any order."""
    values = [float(t) for t in text.split(",")]
    if len(values) != 6:
        raise argparse.ArgumentTypeError("a box needs 6 numbers: xmin,ymin,zmin,xmax,ymax,zmax")
    a, b = np.array(values[:3]), np.array(values[3:])
    return np.minimum(a, b), np.maximum(a, b)


def box_from_highlights(spec, margin):
    """'path/highlights.json:object_id' -> the object's box (from the segmentation), enlarged.

    highlights.json (written by src/segmentation/export_highlights.py) stores box_min/box_max
    per object: the 2-98 percentile box of the object's Gaussian centres, in the PLY's own
    coordinates. The margin covers the 2 % tails and parts SAM did not label.
    """
    path, _, object_id = spec.rpartition(":")
    if not path:
        raise argparse.ArgumentTypeError("use path/highlights.json:object_id")
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for obj in manifest["objects"]:
        if object_id in (obj["id"], obj.get("prompt")):
            lo, hi = np.array(obj["box_min"]), np.array(obj["box_max"])
            return lo - margin, hi + margin, manifest.get("ply_sha256")
    raise argparse.ArgumentTypeError(f"{object_id!r} not in {path}")


def inside(xyz, box):
    """True for centres inside the axis-aligned box (lo, hi), borders included."""
    lo, hi = box
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)


def scene_diagonal(xyz, opacity):
    """Size of the scene: diagonal of the 1-99 % box of reasonably visible centres.

    Percentiles ignore the far floaters that would inflate a plain min/max box; the opacity
    gate ignores the haze. Used to turn the *_frac preset values into scene units.
    """
    solid = xyz[opacity >= 0.1]
    if len(solid) < 100:          # tiny or synthetic input: fall back to every centre
        solid = xyz
    lo, hi = np.percentile(solid, 1, axis=0), np.percentile(solid, 99, axis=0)
    return float(np.linalg.norm(hi - lo))


def outlier_mask(xyz, k, n_std):
    """Statistical outlier removal on centres. Returns True for OUTLIERS.

    For every centre: mean distance to its k nearest neighbours (excluding itself). A centre is
    an outlier when that mean exceeds mean + n_std * std over all centres.
    """
    if len(xyz) <= k:
        return np.zeros(len(xyz), dtype=bool)
    tree = cKDTree(xyz)
    dist, _ = tree.query(xyz, k=k + 1, workers=-1)   # column 0 is the point itself (distance 0)
    mean_dist = dist[:, 1:].mean(axis=1)
    limit = mean_dist.mean() + n_std * mean_dist.std()
    return mean_dist > limit


def small_cluster_mask(xyz, radius, min_size):
    """Connected components of centres closer than `radius`. Returns True for SMALL ones.

    Edges: each centre to its (at most CLUSTER_MAX_NEIGHBOURS) nearest neighbours within the
    radius, which keeps memory bounded. Components with fewer than `min_size` centres are
    reported, i.e. specks and small blobs floating away from every surface.
    """
    n = len(xyz)
    if n == 0:
        return np.zeros(0, dtype=bool)
    k = min(CLUSTER_MAX_NEIGHBOURS + 1, n)
    dist, idx = cKDTree(xyz).query(xyz, k=k, distance_upper_bound=radius, workers=-1)
    dist, idx = np.atleast_2d(dist)[:, 1:], np.atleast_2d(idx)[:, 1:]
    valid = np.isfinite(dist)            # missing neighbours come back as inf / index n
    rows = np.repeat(np.arange(n), valid.sum(axis=1))
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, idx[valid])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return sizes[labels] < min_size


def clean(vertices, params, protect_boxes=(), crop_box=None, log=print):
    """Run the filters. Returns (keep mask, report dict). Never modifies `vertices`."""
    n = len(vertices)
    keep = plyio.finite_rows(vertices)
    report = {"input": n, "removed": {"nan": int(n - keep.sum())}, "spared_by_protect": {}}

    # NaN rows are dropped first so the decoded values below are all finite.
    xyz = np.zeros((n, 3))
    xyz[keep] = plyio.positions(vertices[keep])
    opacity = np.zeros(n)
    opacity[keep] = plyio.opacities(vertices[keep])     # stored logit -> sigmoid
    size = np.zeros(n)
    size[keep] = plyio.scales(vertices[keep]).max(axis=1)  # stored log -> exp, largest axis

    protected = np.zeros(n, dtype=bool)
    for box in protect_boxes:
        protected |= inside(xyz, box) & keep
    report["protected"] = int(protected.sum())

    diag = scene_diagonal(xyz[keep], opacity[keep])
    p = dict(params)
    p.setdefault("fog_scale", p["fog_scale_frac"] * diag)
    p.setdefault("cluster_radius", p["cluster_radius_frac"] * diag)
    report["scene_diagonal"] = round(diag, 5)
    report["parameters"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in p.items()}

    def apply(name, drop):
        """Remove `drop` (among currently kept rows) except protected rows; log the counts."""
        drop = drop & keep
        spared = drop & protected
        drop &= ~protected
        keep[drop] = False
        report["removed"][name] = int(drop.sum())
        report["spared_by_protect"][name] = int(spared.sum())
        log(f"  {name:9s} removed {drop.sum():>9,}  (spared in protect boxes: {spared.sum():,})")

    log(f"  {'nan':9s} removed {report['removed']['nan']:>9,}")
    t = time.perf_counter()
    apply("opacity", opacity < p["min_opacity"])
    if p["fog"]:
        apply("fog", (size > p["fog_scale"]) & (opacity < p["fog_opacity"]))
    else:
        report["removed"]["fog"] = 0
    # The neighbourhood filters run on the survivors only, so already removed junk does not
    # make its neighbours look "dense" or "connected".
    idx = np.nonzero(keep)[0]
    out = np.zeros(n, dtype=bool)
    out[idx] = outlier_mask(xyz[idx], p["outlier_k"], p["outlier_std"])
    apply("outliers", out)
    idx = np.nonzero(keep)[0]
    small = np.zeros(n, dtype=bool)
    small[idx] = small_cluster_mask(xyz[idx], p["cluster_radius"], p["min_cluster_size"])
    apply("clusters", small)
    if crop_box is not None:
        apply("crop", ~inside(xyz, crop_box))
    else:
        report["removed"]["crop"] = 0
    report["kept"] = int(keep.sum())
    report["removed_total"] = int(n - keep.sum())
    report["removed_percent"] = round(100.0 * (n - keep.sum()) / max(n, 1), 3)
    report["filter_seconds"] = round(time.perf_counter() - t, 1)
    return keep, report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="3DGS PLY (never modified)")
    parser.add_argument("--out", required=True, type=Path, help="new output folder")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="default")
    parser.add_argument("--name", help="output file name (default <input>_cpu_<preset>.ply)")
    g = parser.add_argument_group("overrides (default: from the preset)")
    g.add_argument("--min-opacity", type=float, help="drop opacity below this (after sigmoid)")
    g.add_argument("--fog", action=argparse.BooleanOptionalAction, help="large+transparent filter")
    g.add_argument("--fog-scale", type=float, help="largest axis above this (scene units)")
    g.add_argument("--fog-opacity", type=float, help="... and opacity below this")
    g.add_argument("--outlier-k", type=int, help="neighbours for the outlier filter")
    g.add_argument("--outlier-std", type=float, help="drop beyond mean + n * std")
    g.add_argument("--cluster-radius", type=float, help="link distance (scene units)")
    g.add_argument("--min-cluster-size", type=int, help="drop components smaller than this")
    r = parser.add_argument_group("regions (coordinates in the splat's own frame)")
    r.add_argument("--crop-box", type=parse_box, help="keep only xmin,ymin,zmin,xmax,ymax,zmax")
    r.add_argument("--protect-box", type=parse_box, action="append", default=[],
                   help="xmin,ymin,zmin,xmax,ymax,zmax; only the NaN filter acts inside")
    r.add_argument("--protect-object", action="append", default=[],
                   help="highlights.json:object_id (box from the SAM segmentation)")
    r.add_argument("--protect-margin", type=float, default=0.10,
                   help="enlarge --protect-object boxes by this (scene units, default 0.10)")
    return parser


def main():
    args = build_parser().parse_args()
    params = dict(PRESETS[args.preset])
    for key in ("min_opacity", "fog", "fog_scale", "fog_opacity", "outlier_k", "outlier_std",
                "cluster_radius", "min_cluster_size"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)

    t0 = time.perf_counter()
    ply, vertices = plyio.read_splat(args.input)
    print(f"{args.input}: {len(vertices):,} Gaussians, preset {args.preset}")

    boxes = list(args.protect_box)
    for spec in args.protect_object:
        lo, hi, sha = box_from_highlights(spec, args.protect_margin)
        boxes.append((lo, hi))
        print(f"  protect {spec}: {lo.round(3).tolist()} .. {hi.round(3).tolist()}"
              + ("" if sha else " (no ply_sha256 in manifest)"))

    keep, report = clean(vertices, params, boxes, args.crop_box)
    name = args.name or f"{args.input.stem}_cpu_{args.preset}.ply"
    out_ply = args.out / name
    plyio.write_subset(ply, vertices, keep, out_ply)
    np.save(args.out / "kept_indices.npy", np.nonzero(keep)[0].astype(np.int64))

    report.update({
        "route": "cpu", "preset": args.preset, "input_file": str(args.input),
        "output": name, "command": " ".join(sys.argv),
        "protect_boxes": [[lo.tolist(), hi.tolist()] for lo, hi in boxes],
        "crop_box": [b.tolist() for b in args.crop_box] if args.crop_box else None,
        "seconds": round(time.perf_counter() - t0, 1),
    })
    (args.out / "result.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"kept {report['kept']:,} of {report['input']:,} "
          f"({report['removed_percent']} % removed) -> {out_ply}")


if __name__ == "__main__":
    main()
