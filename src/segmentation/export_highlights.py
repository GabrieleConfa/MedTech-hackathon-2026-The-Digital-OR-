"""Bundle label_splats results into one highlight set the Unity viewer reads.

Writes <out>/highlights.json and one <id>.labels file per object: one byte per Gaussian, in the
PLY's row order (1 = belongs to the object). Unity loads the original PLY, checks that the
manifest belongs to it (SHA-256 + Gaussian count) and recolours the chosen objects at runtime.

Example:
  python src/segmentation/export_highlights.py --ply data/raw/sala/results/ply/point_cloud_6999.ply
      --result outputs/seg_sala/result:robot_arm outputs/seg_sala/result_whitebox:white_box
      --out outputs/seg_sala/highlights
  --color object_id=r,g,b (0..1, repeatable) overrides the palette colour of one object, e.g.
      --color table_central=1,0.1,0.05 --color table_blue=0.1,0.35,1
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_io import columns, digest, load_json, new_output, save_json, vertices

# Distinct, saturated colours that stand out against a white operating room.
PALETTE = [(1.0, 0.1, 0.05), (0.1, 0.9, 0.2), (0.15, 0.45, 1.0), (1.0, 0.75, 0.0),
           (0.9, 0.2, 0.9), (0.0, 0.9, 0.9)]


def parse_result(text):
    """'folder:object_id' or 'folder' (id taken from the prompt)."""
    folder, _, object_id = text.rpartition(":") if ":" in Path(text).name else (text, "", "")
    return Path(folder), object_id


def parse_colors(items, parser):
    """['id=r,g,b', ...] -> {id: [r, g, b]} with components in 0..1."""
    colors = {}
    for item in items:
        object_id, _, rgb = item.partition("=")
        try:
            values = [float(v) for v in rgb.split(",")]
        except ValueError:
            values = []
        if not object_id or len(values) != 3 or not all(0.0 <= v <= 1.0 for v in values):
            parser.error(f"--color {item!r}: expected object_id=r,g,b with values in 0..1")
        colors[object_id] = values
    return colors


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", required=True, type=Path, help="the PLY Unity loads (original)")
    parser.add_argument("--result", required=True, nargs="+",
                        help="label_splats output folders, optionally folder:object_id")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--color", action="append", default=[], metavar="ID=R,G,B",
                        help="colour of one object (0..1 per channel); default: the palette")
    args = parser.parse_args()
    colors = parse_colors(args.color, parser)

    ply_hash = digest(args.ply)
    points = vertices(args.ply)
    xyz = columns(points, ("x", "y", "z"))
    objects = []
    with new_output(args.out) as out:
        for index, text in enumerate(args.result):
            folder, object_id = parse_result(text)
            meta = load_json(folder / "geometry.json")
            if meta["ply_sha256"] != ply_hash:
                parser.error(f"{folder} was labelled on another PLY.")
            labels = np.load(folder / "labels.npy").astype(np.uint8)
            if len(labels) != len(xyz):
                parser.error(f"{folder}: {len(labels)} labels for {len(xyz)} Gaussians.")
            if meta["status"] != "detected" or not labels.any():
                print(f"Skipping {folder}: status {meta['status']}.")
                continue
            prompt = meta["prompt"]
            object_id = object_id or "".join(c if c.isalnum() else "_"
                                             for c in prompt.lower()).strip("_")
            if any(o["id"] == object_id for o in objects):
                parser.error(f"Duplicate object id {object_id}.")
            pts = xyz[labels == 1]
            # 2-98 percentile box: a few stray Gaussians do not inflate the registry box.
            lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
            (out / f"{object_id}.labels").write_bytes(labels.tobytes())
            objects.append({
                "id": object_id, "display_name": object_id.replace("_", " ").capitalize(),
                "prompt": prompt, "labels": f"{object_id}.labels",
                "color": colors.get(object_id, list(PALETTE[index % len(PALETTE)])), "count": int(labels.sum()),
                "box_min": lo.tolist(), "box_max": hi.tolist(),
                "median": np.median(pts, axis=0).tolist(),
            })
            print(f"{object_id}: {labels.sum()} Gaussians ({prompt!r})")
        if not objects:
            parser.error("No detected objects to export.")
        unknown = set(colors) - {o["id"] for o in objects}
        if unknown:
            parser.error(f"--color for unknown object(s): {', '.join(sorted(unknown))}")
        save_json(out / "highlights.json", {
            "version": 1, "ply_sha256": ply_hash, "gaussian_count": len(xyz),
            "coordinates": "source PLY", "objects": objects,
        })
    print(f"{len(objects)} object(s) written to {args.out}")


if __name__ == "__main__":
    main()
