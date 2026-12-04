"""Carry a Unity highlight set (segmentation labels) over to a cleaned splat.

What:  reads a highlight folder written by src/segmentation/export_highlights.py for the
       ORIGINAL splat (highlights.json + one byte per Gaussian per object), keeps only the rows
       listed in the cleanup's kept_indices.npy, and writes a new highlight folder whose
       manifest names the CLEANED PLY (its SHA-256 and Gaussian count). Object boxes, medians,
       colours and names are copied unchanged: the cleanup only deletes Gaussians, so the
       coordinates are identical.
Why:   Unity loads a highlight set only if its SHA-256 and row count match the loaded PLY (the
       labels are row indices). Without this, the cleaned file shows no robot/box highlights.
How it connects: input = outputs/seg_aruco/highlights + outputs/splat_cleanup/<run>/<preset>/;
       output = a new folder (never overwrites); point SplatConfig.highlightManifestPath at it.

Usage:
  .venv/Scripts/python.exe tools/splat_cleanup/remap_highlights.py \
      --highlights outputs/seg_aruco/highlights \
      --cleaned outputs/splat_cleanup/20261204_aruco_v2/st_gentle/point_cloud_19999_st_gentle.ply \
      --out outputs/seg_aruco/highlights_st_gentle
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    """SHA-256 of a file, read in 8 MB chunks (the PLY is a few hundred MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--highlights", required=True, type=Path, help="folder of the original set")
    parser.add_argument("--cleaned", required=True, type=Path, help="cleaned PLY")
    parser.add_argument("--kept", type=Path, help="kept_indices.npy (default: next to --cleaned)")
    parser.add_argument("--out", required=True, type=Path, help="new folder")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new folder")

    manifest = json.loads((args.highlights / "highlights.json").read_text(encoding="utf-8"))
    kept = np.load(args.kept or args.cleaned.parent / "kept_indices.npy")
    args.out.mkdir(parents=True)
    for obj in manifest["objects"]:
        labels = np.fromfile(args.highlights / obj["labels"], dtype=np.uint8)
        if len(labels) != manifest["gaussian_count"]:
            raise SystemExit(f"{obj['labels']}: {len(labels)} labels, expected "
                             f"{manifest['gaussian_count']}")
        remapped = labels[kept]                       # row i of the cleaned file = row kept[i]
        remapped.tofile(args.out / obj["labels"])
        print(f"{obj['id']}: {int(labels.sum())} -> {int(remapped.sum())} labelled Gaussians")
        obj["count"] = int(remapped.sum())
    manifest["source_highlights"] = str(args.highlights)
    manifest["ply_sha256"] = sha256(args.cleaned)
    manifest["gaussian_count"] = len(kept)
    (args.out / "highlights.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"written {args.out} for {args.cleaned.name} ({len(kept):,} Gaussians)")


if __name__ == "__main__":
    main()
