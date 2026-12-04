"""Convert a gsplat training checkpoint (.pt) into a 3DGS PLY that Unity loads (local).

What:  writes the standard 3DGS PLY layout used by our scene files (checked against the
       teammate's point_cloud_19999.ply): x y z, f_dc_0..2, f_rest_0..44, opacity, scale_0..2,
       rot_0..3, binary little endian, float32. Values are stored raw as gsplat keeps them
       (opacity as logit, scales as log, quaternion wxyz), and the 15 higher-order spherical-
       harmonics coefficients per colour channel are written channel by channel (shN is
       (N, 15, 3); f_rest is its (N, 3, 15) transpose, flattened).
Why:   Difix3D's trainer saves only checkpoints; the Unity viewer needs a PLY.
       `--check-against` converts a checkpoint whose PLY we already have and compares every value
       bit for bit, to prove the layout is right before trusting it on a new checkpoint.
How it connects: input = ckpt copied back from the workstation; output = a *_VISUAL_ONLY.ply
       in outputs/difix/<run>/step3/ (never overwrites).

Usage:
  .venv/Scripts/python.exe tools/difix_remote/ckpt_to_ply.py --ckpt <ckpt.pt> --out <out.ply> \
      [--check-against <reference.ply>]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement


def ckpt_to_vertices(ckpt_path):
    """Structured numpy array (one row per Gaussian) in the 3DGS PLY property order."""
    s = torch.load(ckpt_path, map_location="cpu", weights_only=False)["splats"]
    n = s["means"].shape[0]
    rest = s["shN"].transpose(1, 2).reshape(n, -1)          # (N, 3*15), channel-major
    cols = ([("x", s["means"][:, 0]), ("y", s["means"][:, 1]), ("z", s["means"][:, 2])]
            + [(f"f_dc_{i}", s["sh0"][:, 0, i]) for i in range(3)]
            + [(f"f_rest_{i}", rest[:, i]) for i in range(rest.shape[1])]
            + [("opacity", s["opacities"])]
            + [(f"scale_{i}", s["scales"][:, i]) for i in range(3)]
            + [(f"rot_{i}", s["quats"][:, i]) for i in range(4)])
    out = np.empty(n, dtype=[(name, "<f4") for name, _ in cols])
    for name, t in cols:
        out[name] = t.float().numpy()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-against", type=Path, help="PLY made from the same checkpoint")
    args = parser.parse_args()
    verts = ckpt_to_vertices(args.ckpt)
    print(f"{len(verts):,} Gaussians in {args.ckpt.name}")

    if args.check_against:
        ref = PlyData.read(str(args.check_against))["vertex"].data
        names_ok = ref.dtype.names == verts.dtype.names
        bits_ok = names_ok and len(ref) == len(verts) and all(
            np.array_equal(ref[n].view(np.uint32), verts[n].view(np.uint32)) for n in ref.dtype.names)
        print(f"layout identical: {names_ok}; every value bit-identical: {bits_ok}")
        if not bits_ok:
            raise SystemExit("conversion does not reproduce the reference PLY")

    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; refusing to overwrite")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(verts, "vertex")], byte_order="<").write(str(args.out))
        print(f"written {args.out} ({args.out.stat().st_size / 2**20:.0f} MiB)")


if __name__ == "__main__":
    main()
