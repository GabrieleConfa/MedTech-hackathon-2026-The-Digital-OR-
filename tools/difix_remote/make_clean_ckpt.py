"""Build a gsplat checkpoint that holds only the Gaussians kept by the splat cleanup (local).

What:  loads the teammate's gsplat checkpoint (dict with "step" and "splats": means, opacities,
       quats, scales, sh0, shN, one row per Gaussian), keeps the rows listed in the cleanup's
       kept_indices.npy, and saves a new checkpoint in the same format. Then it checks the
       result against the cleaned PLY: same row count and identical positions (the PLY rows
       were written from the same checkpoint, in the same order).
Why:   Difix3D's trainer (examples/gsplat/simple_trainer_difix3d.py --ckpt) continues training
       from a gsplat checkpoint. Starting from the cleaned Gaussians means the distilled splat
       does not bring the haze back. The input checkpoint is only read, never changed.
How it connects: input = data/sala_aruco_v2/results/ckpts/ckpt_19999_rank0.pt +
       outputs/splat_cleanup/<run>/st_gentle/kept_indices.npy; output goes to
       outputs/difix/<run>/step3_inputs/ (git-ignored) and is uploaded only with approval.

Usage:
  .venv/Scripts/python.exe tools/difix_remote/make_clean_ckpt.py \
      --ckpt data/sala_aruco_v2/results/ckpts/ckpt_19999_rank0.pt \
      --cleaned outputs/splat_cleanup/20261204_aruco_v2/st_gentle/point_cloud_19999_st_gentle.ply \
      --out outputs/difix/20261204_aruco_v2/step3_inputs/ckpt_19999_st_gentle.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--cleaned", required=True, type=Path, help="cleaned PLY (for the check)")
    parser.add_argument("--kept", type=Path, help="kept_indices.npy (default: next to --cleaned)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    kept = torch.from_numpy(np.load(args.kept or args.cleaned.parent / "kept_indices.npy")).long()
    n = ckpt["splats"]["means"].shape[0]
    if int(kept.max()) >= n or not bool((kept[1:] > kept[:-1]).all()):
        raise SystemExit("kept indices out of range or not ascending")

    splats = {k: v[kept].clone() for k, v in ckpt["splats"].items()}   # same row order as the PLY
    out = {"step": ckpt["step"], "splats": splats}

    # Check: the cleaned PLY has the same positions in the same order.
    v = PlyData.read(str(args.cleaned))["vertex"]
    ply_xyz = np.stack([v["x"], v["y"], v["z"]], axis=1)
    same = np.array_equal(ply_xyz, splats["means"].numpy())
    print(f"{n:,} -> {len(kept):,} Gaussians; positions identical to the cleaned PLY: {same}")
    if not same:
        raise SystemExit("checkpoint and cleaned PLY disagree; not written")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"written {args.out} ({args.out.stat().st_size / 2**20:.0f} MiB), step {out['step']}")


if __name__ == "__main__":
    main()
