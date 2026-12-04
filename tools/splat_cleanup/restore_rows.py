"""Turn a SplatTransform result into a bit-exact deletion of the input splat.

What:  finds, for every Gaussian in a SplatTransform output, the input row it came from, and
       writes those ORIGINAL input rows (same properties, order, dtypes, bits) as the cleaned
       PLY. Also saves kept_indices.npy and result.json for the report.
Why:   SplatTransform v3.13.1 keeps positions, rotations, scales and colours bit-identical
       and keeps the row order, but (checked on our splat) it
         * rewrites the property order (x y z rot scale opacity f_dc f_rest instead of the
           gsplat order x y z f_dc f_rest opacity scale rot), and
         * re-encodes opacity: it stores opacity after the sigmoid internally and writes the
           logit back, which changes the last bits of ~5 % of the opacities (max 4e-5).
       Our rule is that kept Gaussians must not change at all, so SplatTransform is used only
       to DECIDE which Gaussians to keep; the bytes always come from the input.
How it connects: called by run_splat_transform.ps1 after each preset. Matching uses every
       property except opacity (bit-exact); the opacity difference is measured and must stay
       below --max-opacity-diff, otherwise the row counts as unmatched and the script fails.

Usage:
  .venv/Scripts/python.exe tools/splat_cleanup/restore_rows.py --input <in.ply> \
      --raw <splat_transform_output.ply> --out <folder> --name <cleaned.ply> \
      --preset default --command-file <folder>/command.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plyio


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="original PLY (read-only)")
    parser.add_argument("--raw", required=True, type=Path, help="SplatTransform output PLY")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", required=True, help="file name of the cleaned PLY")
    parser.add_argument("--preset", required=True)
    parser.add_argument("--command-file", type=Path, help="text file with the exact command")
    parser.add_argument("--max-opacity-diff", type=float, default=1e-3,
                        help="largest accepted |logit difference| of the re-encoded opacity")
    args = parser.parse_args()

    ply, source = plyio.read_splat(args.input)
    _, raw = plyio.read_splat(args.raw)
    src_names, raw_names = plyio.property_names(source), plyio.property_names(raw)
    missing = sorted(set(src_names) - set(raw_names))
    extra = sorted(set(raw_names) - set(src_names))
    if missing:
        sys.exit(f"FAIL: SplatTransform output lacks properties {missing}")

    # Match on everything except opacity (bit-exact), then check opacity separately.
    names = [n for n in src_names if n != "opacity"]
    index = plyio.match_rows(source, raw, names)
    unmatched = int((index < 0).sum())
    opacity_diff = np.abs(raw["opacity"][index >= 0].astype(np.float64)
                          - source["opacity"][index[index >= 0]].astype(np.float64))
    max_diff = float(opacity_diff.max()) if len(opacity_diff) else 0.0
    changed = int((opacity_diff > 0).sum())
    ascending = bool(np.all(np.diff(index[index >= 0]) > 0))

    problems = []
    if unmatched:
        problems.append(f"{unmatched} output rows have no input row with the same values")
    if max_diff > args.max_opacity_diff:
        problems.append(f"opacity changed by up to {max_diff:.3g} (limit {args.max_opacity_diff})")
    if not ascending:
        problems.append("rows were reordered or duplicated")
    if problems:
        sys.exit("FAIL: " + "; ".join(problems))

    kept = index  # ascending input indices of the kept Gaussians
    plyio.write_subset(ply, source, kept, args.out / args.name)
    np.save(args.out / "kept_indices.npy", kept.astype(np.int64))
    command = args.command_file.read_text(encoding="utf-8").strip() if args.command_file else ""
    result = {
        "route": "splat-transform", "preset": args.preset, "input_file": str(args.input),
        "output": args.name, "command": command,
        "input": len(source), "kept": len(kept),
        "removed_total": int(len(source) - len(kept)),
        "removed_percent": round(100.0 * (len(source) - len(kept)) / len(source), 3),
        "raw_output_check": {
            "property_order_changed": raw_names != src_names,
            "raw_property_order": raw_names, "extra_properties": extra,
            "rows_with_changed_opacity_bits": changed,
            "max_opacity_logit_difference": max_diff,
            "verdict": ("raw SplatTransform output changes kept Gaussians (opacity re-encoded"
                        " and/or property order); the cleaned PLY uses the original rows")
            if (changed or raw_names != src_names) else "raw output was already bit-exact",
        },
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{args.preset}: kept {len(kept):,} of {len(source):,} "
          f"({result['removed_percent']} % removed); raw output had {changed:,} re-encoded "
          f"opacities (max {max_diff:.2g}); wrote original rows to {args.out / args.name}")


if __name__ == "__main__":
    main()
