"""Export undistorted frames + camera poses in the PLY's frame (no gsplat checkout, no GPU).

Reads the COLMAP dataset the splat was trained on (images/ + sparse/0/*.bin) and repeats the
geometry of gsplat's COLMAP loader (colmap_io.py): downscale factor, undistortion, world
normalization. Pass the same --data-factor and --normalize/--no-normalize as the training run.

Writes <out>/rgb/<id>.png and <out>/views.json (K, camera-to-world, size per frame).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import load_scene
from scene_io import columns, digest, new_output, save_json, sigmoid, vertices


def load_rgb(scene, index):
    """The frame as gsplat's Dataset loads it (before undistortion), RGB uint8."""
    path = scene.image_paths[index]
    with Image.open(path if path is not None else scene.full_paths[index]) as source:
        image = source.convert("RGB")
        if path is None:  # factor > 1 without a PNG images_<factor>/ folder
            w, h = image.size
            size = (round(w / scene.factor), round(h / scene.factor))
            image = image.resize(size, Image.Resampling.BICUBIC)
        return np.asarray(image)


def rescale_to_loaded_size(scene):
    """gsplat checks one loaded image against the COLMAP size and rescales every K by it."""
    actual_h, actual_w = load_rgb(scene, 0).shape[:2]
    colmap_w, colmap_h = scene.sizes[scene.camera_ids[0]]
    s_w, s_h = actual_w / colmap_w, actual_h / colmap_h
    for cid, K in scene.Ks.items():
        K[0, :] *= s_w
        K[1, :] *= s_h
        w, h = scene.sizes[cid]
        scene.sizes[cid] = (int(w * s_w), int(h * s_h))


def undistortion_maps(scene):
    """Per camera: (mapx, mapy, roi, K_undistorted), or None for pinhole cameras."""
    maps = {}
    for cid, params in scene.dist.items():
        if len(params) == 0:
            maps[cid] = None
            continue
        K, size = scene.Ks[cid], scene.sizes[cid]
        K_new, roi = cv2.getOptimalNewCameraMatrix(K, params, size, 0)
        mapx, mapy = cv2.initUndistortRectifyMap(K, params, None, K_new, size, cv2.CV_32FC1)
        maps[cid] = (mapx, mapy, roi, K_new)
    return maps


def alignment_check(ply, camtoworlds):
    """Share of camera centres inside the robust box of the opaque Gaussians.

    Cameras that filmed a room stand inside it. A low share means the poses are not in the
    PLY's frame (usually a wrong --normalize/--no-normalize or a different COLMAP run).
    """
    points = vertices(ply)
    xyz = columns(points, ("x", "y", "z"))[sigmoid(points["opacity"]) >= 0.3]
    if len(xyz) < 100:
        return None
    lo, hi = np.percentile(xyz, 1, axis=0), np.percentile(xyz, 99, axis=0)
    centres = camtoworlds[:, :3, 3]
    return float(np.mean(np.all((centres >= lo) & (centres <= hi), axis=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path,
                        help="COLMAP folder with images/ and sparse/0/")
    parser.add_argument("--ply", required=True, type=Path, help="3DGS PLY of the same run")
    parser.add_argument("--data-factor", required=True, type=int, help="training data_factor")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, required=True,
                        help="training normalize_world_space (gsplat default: on)")
    parser.add_argument("--test-every", type=int, default=8,
                        help="only labels frames as train/val, like the trainer")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.data_factor < 1 or args.test_every < 1:
        parser.error("--data-factor and --test-every must be positive.")

    scene = load_scene(args.dataset, args.data_factor, args.normalize)
    rescale_to_loaded_size(scene)
    maps = undistortion_maps(scene)
    share = alignment_check(args.ply, scene.camtoworlds)
    if share is not None:
        print(f"Alignment check: {share:.0%} of the cameras stand inside the splat's box.")
        if share < 0.5:
            print("WARNING: poses may not match the PLY. Check --normalize and --data-factor, "
                  "and that the dataset is the one this PLY was trained on.")

    records = []
    with new_output(args.out) as out:
        (out / "rgb").mkdir()
        for index, name in enumerate(scene.image_names):
            cid = scene.camera_ids[index]
            rgb = load_rgb(scene, index)
            K = scene.Ks[cid]
            if maps[cid] is not None:
                # Like gsplat: crop to the ROI but keep K_undistorted as is (no cx/cy shift),
                # because the splat was trained with exactly these images and intrinsics.
                mapx, mapy, (x, y, w, h), K = maps[cid]
                rgb = cv2.remap(rgb, mapx, mapy, cv2.INTER_LINEAR)[y:y + h, x:x + w]
            frame_id = f"{index:06d}"
            filename = f"rgb/{frame_id}.png"
            Image.fromarray(np.ascontiguousarray(rgb)).save(out / filename)
            records.append({"id": frame_id, "source": name,
                                "split": "val" if index % args.test_every == 0 else "train",
                                "rgb": filename, "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                                "K": np.asarray(K).tolist(),
                                "camtoworld": scene.camtoworlds[index].tolist()})
            print(f"{index + 1}/{len(scene.image_names)} {name}", flush=True)
        save_json(out / "views.json", {"ply_sha256": digest(args.ply),
                                           "data_factor": args.data_factor,
                                           "normalize": args.normalize,
                                           "colmap_to_ply": scene.transform.tolist(),
                                           "views": records})
    print(f"{len(records)} views exported to {args.out}")


if __name__ == "__main__":
    main()
