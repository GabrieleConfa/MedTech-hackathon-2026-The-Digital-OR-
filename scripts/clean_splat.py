"""Clean a trained 3DGS `.ply`: remove nearly transparent, huge, far-away and isolated Gaussians.

Writes `<name>_clean.ply` next to the input (never overwrites the input) and prints how many
Gaussians each filter removed. Filters run in order; see `digital_or.cleaning` for details.

Examples (from the repo root):
    .venv/Scripts/python.exe scripts/clean_splat.py path/to/camera_v3.ply
    .venv/Scripts/python.exe scripts/clean_splat.py in.ply --min-opacity 0.02 --dry-run
    .venv/Scripts/python.exe scripts/clean_splat.py in.ply --no-isolated -o out.ply
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from digital_or.cleaning import CleanParams, clean, read_gaussian_ply, write_gaussian_ply


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    d = CleanParams()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("input", type=Path, help="3DGS .ply (binary little endian)")
    p.add_argument("-o", "--output", type=Path, help="output path (default: <input>_clean.ply)")
    p.add_argument("--dry-run", action="store_true", help="print the report, write nothing")
    p.add_argument("--force", action="store_true", help="overwrite the output if it exists")

    g = p.add_argument_group("filters")
    g.add_argument("--min-opacity", type=float, default=d.min_opacity,
                   help="drop Gaussians below this opacity, 0..1 (default %(default)s)")
    g.add_argument("--max-scale-percentile", type=float, default=d.max_scale_percentile,
                   help="drop Gaussians whose largest axis is above this percentile "
                        "(default %(default)s)")
    g.add_argument("--box-percentile", type=float, default=d.box_percentile,
                   help="robust room box = [p, 100-p] percentile of centres (default %(default)s)")
    g.add_argument("--box-margin", type=float, default=d.box_margin,
                   help="fraction of each box extent added on every side (default %(default)s)")
    g.add_argument("--sor-neighbors", type=int, default=d.sor_neighbors,
                   help="neighbours for the isolation test (default %(default)s)")
    g.add_argument("--sor-std-ratio", type=float, default=d.sor_std_ratio,
                   help="isolated if mean neighbour distance > mean + ratio * std "
                        "(default %(default)s)")
    g.add_argument("--no-opacity", action="store_true", help="switch the opacity filter off")
    g.add_argument("--no-scale", action="store_true", help="switch the scale filter off")
    g.add_argument("--no-box", action="store_true", help="switch the box filter off")
    g.add_argument("--no-isolated", action="store_true", help="switch the isolation filter off")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    params = CleanParams(
        min_opacity=None if a.no_opacity else a.min_opacity,
        max_scale_percentile=None if a.no_scale else a.max_scale_percentile,
        box_percentile=a.box_percentile,
        box_margin=None if a.no_box else a.box_margin,
        sor_neighbors=None if a.no_isolated else a.sor_neighbors,
        sor_std_ratio=a.sor_std_ratio,
    )
    output = a.output or a.input.with_name(f"{a.input.stem}_clean{a.input.suffix}")
    if output.resolve() == a.input.resolve():
        print("error: output would overwrite the input", file=sys.stderr)
        return 2
    if output.exists() and not (a.force or a.dry_run):
        print(f"error: {output} exists (use --force to overwrite)", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    ply = read_gaussian_ply(a.input)
    cleaned, report = clean(ply, params)
    print("\n".join(report.lines()))
    if a.dry_run:
        print(f"dry run, nothing written ({time.perf_counter() - t0:.1f} s)")
        return 0
    write_gaussian_ply(cleaned, output)
    print(f"wrote {output} ({time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
