"""Step 1 of the splat cleanup: inspect a 3DGS PLY before touching it.

What:  reports the number of Gaussians, the property names, the spherical-harmonics degree,
       the bounding box and the distributions of opacity and scale, and saves histograms.
Why:   cleanup thresholds only make sense against the actual distributions (an MCMC-trained
       splat, for example, has most of its Gaussians at a very low opacity on purpose). The
       report is also the "before" reference for the verification.
How it connects: writes <out>/inspect.json and <out>/histograms.png; verify_and_report.py
       includes both in REPORT.md. Read-only on the input.

Remember the storage conventions (see plyio.py): opacity is stored BEFORE the sigmoid (a
logit) and scales are stored as natural logarithms. Both are converted here before any
statistic is computed, so every number printed is a real opacity in [0, 1] or a real size in
scene units.

Usage:
  .venv/Scripts/python.exe tools/splat_cleanup/inspect_splat.py --ply <in.ply> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plyio

# Opacity levels whose "share of Gaussians below" is worth knowing when picking a threshold.
OPACITY_LEVELS = (0.004, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 0.5)
PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)


def inspect(ply_path):
    """Return a JSON-serialisable summary of the splat at `ply_path`."""
    ply, v = plyio.read_splat(ply_path)
    xyz = plyio.positions(v)
    opacity = plyio.opacities(v)          # sigmoid(stored logit)
    size = plyio.scales(v).max(axis=1)    # exp(stored log); the largest axis of each Gaussian
    finite = plyio.finite_rows(v)
    xyz_f, opacity_f, size_f = xyz[finite], opacity[finite], size[finite]
    robust_lo, robust_hi = np.percentile(xyz_f, 1, axis=0), np.percentile(xyz_f, 99, axis=0)
    return {
        "file": str(ply_path),
        "file_size_mb": round(Path(ply_path).stat().st_size / 2**20, 1),
        "format": "binary_little_endian",
        "header_comments": list(ply.comments),
        "gaussians": len(v),
        "non_finite_rows": int((~finite).sum()),
        "properties": plyio.property_names(v),
        "property_dtypes": sorted({str(v.dtype[n]) for n in v.dtype.names}),
        "sh_degree": plyio.sh_degree(v),
        "bbox_min": xyz_f.min(axis=0).round(4).tolist(),
        "bbox_max": xyz_f.max(axis=0).round(4).tolist(),
        "bbox_1_99_min": robust_lo.round(4).tolist(),
        "bbox_1_99_max": robust_hi.round(4).tolist(),
        "opacity_percentiles": {str(p): round(float(np.percentile(opacity_f, p)), 5)
                                for p in PERCENTILES},
        "opacity_share_below": {str(t): round(float((opacity_f < t).mean()), 4)
                                for t in OPACITY_LEVELS},
        "max_scale_percentiles": {str(p): round(float(np.percentile(size_f, p)), 5)
                                  for p in PERCENTILES},
        "notes": "opacity = sigmoid(stored logit); scale = exp(stored log), largest axis",
    }, xyz_f, opacity_f, size_f


def save_histograms(opacity, size, xyz, out_png, title):
    """Opacity, size and height histograms in one PNG (matplotlib, no display needed)."""
    import matplotlib
    matplotlib.use("Agg")  # file output only; works without a screen
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(opacity, bins=100, color="#4477aa")
    axes[0].set(title="opacity (after sigmoid)", xlabel="opacity", ylabel="Gaussians",
                yscale="log")
    # Sizes span several orders of magnitude, so a log10 axis shows the shape.
    axes[1].hist(np.log10(np.maximum(size, 1e-9)), bins=100, color="#228833")
    axes[1].set(title="largest axis (after exp)", xlabel="log10(size in scene units)",
                yscale="log")
    axes[2].hist(xyz[:, 1], bins=200, color="#aa3377",
                 range=tuple(np.percentile(xyz[:, 1], [0.5, 99.5])))
    axes[2].set(title="y coordinate of centres (0.5-99.5 %)", xlabel="y", yscale="log")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="folder for inspect.json/png")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary, xyz, opacity, size = inspect(args.ply)
    (args.out / "inspect.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    save_histograms(opacity, size, xyz, args.out / "histograms.png", args.ply.name)

    print(f"{summary['gaussians']:,} Gaussians, SH degree {summary['sh_degree']}, "
          f"{len(summary['properties'])} properties, {summary['non_finite_rows']} non-finite rows")
    print("properties:", " ".join(summary["properties"]))
    print("bbox min", summary["bbox_min"], "max", summary["bbox_max"])
    print("bbox 1-99 % min", summary["bbox_1_99_min"], "max", summary["bbox_1_99_max"])
    print("opacity percentiles:", summary["opacity_percentiles"])
    print("share below opacity:", summary["opacity_share_below"])
    print("largest-axis percentiles:", summary["max_scale_percentiles"])
    print(f"written: {args.out / 'inspect.json'}, {args.out / 'histograms.png'}")


if __name__ == "__main__":
    main()
