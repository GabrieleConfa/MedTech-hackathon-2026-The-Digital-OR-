"""Render the splat from training and novel viewpoints, locally, as input for the Difix test.

What:  renders the 3DGS splat from
         * held-out training cameras (gsplat keeps every 8th image out of training, so the photo
           at that pose is a fair reference for PSNR/SSIM/LPIPS: the splat never saw it), and
         * novel cameras halfway between two neighbouring cameras of the capture path
           (position interpolated linearly, orientation by spherical interpolation, slerp),
       and writes, for every view, the render and the nearest real photo (resized to the render
       size), plus views.json describing poses, which photo belongs to which view, and whether
       that photo has the SAME pose (metrics allowed) or is only the NEAREST one (reference only).
Why:   Difix enhances renders; the comparison needs renders of known poses and the matching
       photos. Rendering locally (SplatTransform's WebGPU rasterizer, no CUDA needed) means the
       PLY and the COLMAP data never have to leave this laptop: only the renders, and the photos
       that are explicitly approved, are uploaded to the remote workstation.
How it connects: reuses the SplatTransform renderer helper of tools/splat_cleanup (including the
       180-degree Z turn SplatTransform applies to PLY data) and the COLMAP reader of
       src/segmentation. Output goes to outputs/difix/<run-id>/inputs/ (git-ignored).

Usage:
  .venv/Scripts/python.exe tools/difix_remote/render_views.py \
      --ply data/sala_aruco_v2/results/ply/point_cloud_19999.ply --dataset data/sala_aruco_v2 \
      --out outputs/difix/<run-id>/inputs
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "splat_cleanup"))
sys.path.insert(0, str(REPO / "src" / "segmentation"))
from colmap_io import load_scene
from verify_and_report import render_track

# SplatTransform turns PLY data 180 degrees about Z on load; the camera must follow (checked
# against a real photo, see tools/splat_cleanup/verify_and_report.py).
TO_VIEWER = np.diag([-1.0, -1.0, 1.0])


def camera(c2w, fov, aspect, name):
    """SplatTransform camera (position, target, up, fov) from an OpenCV camera-to-world matrix."""
    pos, fwd, down = c2w[:3, 3], c2w[:3, 2], c2w[:3, 1]   # OpenCV: +z forward, +y down
    pos, fwd, down = TO_VIEWER @ pos, TO_VIEWER @ fwd, TO_VIEWER @ down
    return {"name": name, "position": pos.tolist(), "target": (pos + fwd).tolist(),
            "up": (-down).tolist(), "fov": fov, "aspect": aspect}


def midpoint_pose(a, b):
    """Pose halfway between two camera-to-world matrices (lerp position, slerp rotation)."""
    rots = Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]]))
    out = np.eye(4)
    out[:3, :3] = Slerp([0.0, 1.0], rots)(0.5).as_matrix()
    out[:3, 3] = 0.5 * (a[:3, 3] + b[:3, 3])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="COLMAP dataset (images, sparse/0)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--width", type=int, default=1024, help="render width (16:9 height)")
    parser.add_argument("--held-out", default="24,152,200,280",
                        help="indices (in sorted image order) of held-out views; must be multiples "
                             "of 8, the gsplat test split")
    parser.add_argument("--novel-after", default="40,120,232,320",
                        help="novel view halfway between image i and i+6 for each i")
    parser.add_argument("--novel-gap", type=int, default=6)
    parser.add_argument("--offpath", default="200:-1.0,-0.4,0;152:0,0,-1.0",
                        help="off-path views 'index:dx,dy,dz;...': camera moved by (dx right, "
                             "dy down, dz forward) meters in its own frame, same orientation. "
                             "These are where a splat shows most artifacts.")
    args = parser.parse_args()
    if args.out.exists():
        sys.exit(f"{args.out} exists; use a new run id")
    (args.out / "renders").mkdir(parents=True)
    (args.out / "photos").mkdir()

    scene = load_scene(args.dataset, 1, False)          # metric splat: no normalization
    names, c2ws = scene.image_names, scene.camtoworlds
    cam_id = scene.camera_ids[0]
    K, (w, h) = scene.Ks[cam_id], scene.sizes[cam_id]
    fov = float(np.degrees(2 * np.arctan(h / (2 * K[1, 1]))))   # vertical field of view
    centres = c2ws[:, :3, 3]

    views = []
    for i in (int(t) for t in args.held_out.split(",")):
        if i % 8:
            sys.exit(f"index {i} is not a held-out view (gsplat test_every 8)")
        views.append({"id": f"heldout_{names[i].rsplit('.', 1)[0]}", "kind": "held-out training pose",
                      "c2w": c2ws[i], "photo": names[i], "same_pose": True})
    for i in (int(t) for t in args.novel_after.split(",")):
        j = i + args.novel_gap
        pose = midpoint_pose(c2ws[i], c2ws[j])
        nearest = int(np.argmin(np.linalg.norm(centres - pose[:3, 3], axis=1)))
        views.append({"id": f"novel_{names[i].rsplit('.', 1)[0]}_{names[j].rsplit('.', 1)[0]}",
                      "kind": f"novel, halfway between {names[i]} and {names[j]}",
                      "c2w": pose, "photo": names[nearest], "same_pose": False,
                      "nearest_distance": float(np.linalg.norm(centres[nearest] - pose[:3, 3]))})

    for item in filter(None, args.offpath.split(";")):
        i, _, offset = item.partition(":")
        i, d = int(i), np.array([float(t) for t in offset.split(",")])
        pose = c2ws[i].copy()
        pose[:3, 3] = pose[:3, 3] + pose[:3, :3] @ d      # move along the camera's own axes
        views.append({"id": f"offpath_{names[i].rsplit('.', 1)[0]}", "same_pose": False,
                      "kind": f"off-path, {names[i]} moved by {d.tolist()} m (right, down, forward)",
                      "c2w": pose, "photo": names[i], "nearest_distance": float(np.linalg.norm(d))})

    cams = [camera(v["c2w"], fov, w / h, v["id"]) for v in views]
    with tempfile.TemporaryDirectory() as tmp:
        renders = render_track(args.ply, cams, args.width, Path(tmp))
    for v, img in zip(views, renders):
        img.save(args.out / "renders" / f"{v['id']}.png")
        photo = Image.open(scene.full_paths[names.index(v["photo"])]).convert("RGB")
        photo.resize(img.size, Image.LANCZOS).save(args.out / "photos" / f"{v['id']}.png")
        v["c2w"] = np.asarray(v["c2w"]).round(6).tolist()
        v["render"], v["photo_file"] = f"renders/{v['id']}.png", f"photos/{v['id']}.png"
    meta = {"ply": str(args.ply), "dataset": str(args.dataset), "width": renders[0].width,
            "height": renders[0].height, "fov_deg": fov, "renderer": "SplatTransform WebGPU",
            "views": views}
    (args.out / "views.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(views)} views rendered at {renders[0].width}x{renders[0].height} -> {args.out}")
    for v in views:
        print(f"  {v['id']}: {v['kind']}; photo {v['photo']}"
              + ("" if v["same_pose"] else f" (nearest, {v['nearest_distance']:.2f} m away)"))


if __name__ == "__main__":
    main()
