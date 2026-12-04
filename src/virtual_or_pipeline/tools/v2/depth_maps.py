"""v2 preprocessing: one depth map per image, in the COLMAP scale.

Depth Anything V2 estimates from a single image a relative depth (actually a disparity,
i.e. 1/depth, up to scale and shift). For every image it is brought to the COLMAP scale
with the 3D points that image sees (usually 1000-2000): 1/z_colmap ≈ s · disparity + t
is estimated with a robust regression. This way white walls and the ceiling, where
COLMAP has no points, also get a depth, and training can use it (--depth-loss).

Writes into SCENE/depth/:
    <name>.npy          depth along the camera axis (COLMAP units), float16,
                        long side ≤ 1024 px, coordinates of the original image; 0 = not valid
    alignment.csv       per image: s, t, median relative error on the COLMAP points, valid yes/no
    params.json         model and settings (to reuse the depth maps in a later run)

Images with a bad alignment (median error > --max-error) get no .npy and training uses
them without depth. Edges between objects (where the estimate is blurry) are set to 0.

Needs the Depth Anything V2 code and weights: ./setup.sh or tools/v2/download_depth.sh
Licenses: Small = Apache 2.0; Base and Large = CC BY-NC 4.0 (non-commercial use only).

    python tools/v2/depth_maps.py data/room [--model large] [--input 518]
"""
import argparse
import contextlib
import csv
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
REPO = ROOT / "third_party" / "Depth-Anything-V2"
ENCODER = {"small": "vits", "base": "vitb", "large": "vitl"}
CONFIG = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}
SAVE_SIDE = 1024


def weights_file(model):
    return REPO / "checkpoints" / f"depth_anything_v2_{ENCODER[model]}.pth"


def available(model):
    """(True, '') if code and weights are there, otherwise (False, what to run)."""
    if not (REPO / "depth_anything_v2" / "dpt.py").is_file() or not weights_file(model).is_file():
        return False, (f"Depth Anything V2 ({model}) is missing. From the project folder run:\n"
                       f"  ./tools/v2/download_depth.sh {model}\n"
                       f"or turn depth off with --depth off")
    return True, ""


def estimator(model, input_size):
    """Function file_path -> relative disparity (H×W, float32) with Depth Anything V2."""
    import torch
    sys.path.insert(0, str(REPO))
    from depth_anything_v2.dpt import DepthAnythingV2
    enc = ENCODER[model]
    net = DepthAnythingV2(**CONFIG[enc])
    net.load_state_dict(torch.load(weights_file(model), map_location="cpu"))
    net = net.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def estimate(path):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        with torch.no_grad():
            return net.infer_image(bgr, input_size).astype(np.float32)
    return estimate


def align(disp, xy, z, rounds=10):
    """1/z ≈ s·disp + t on the COLMAP points, robust. Returns s, t, median relative error, n."""
    H, W = disp.shape
    u = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.round(xy[:, 1]).astype(int), 0, H - 1)
    d, inv = disp[v, u].astype(np.float64), 1.0 / z
    w = np.ones_like(d, bool)
    s, t = 1.0, 0.0
    for _ in range(rounds):
        if w.sum() < 20:
            break
        A = np.stack([d[w], np.ones(w.sum())], 1)
        (s, t), *_ = np.linalg.lstsq(A, inv[w], rcond=None)
        r = inv - (s * d + t)
        mad = 1.4826 * np.median(np.abs(r[w])) + 1e-12
        w = np.abs(r) < 3 * mad
    pred = s * d + t
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.abs(np.where(pred > 0, 1.0 / pred, np.inf) - z) / z
    return float(s), float(t), float(np.median(err)), int(w.sum())


def depth_map(disp, s, t, z_max, edge_threshold):
    """Depth downscaled to SAVE_SIDE, 0 where not valid (behind, too far, edges)."""
    H, W = disp.shape
    f = min(1.0, SAVE_SIDE / max(H, W))
    if f < 1:
        disp = cv2.resize(disp, (round(W * f), round(H * f)), interpolation=cv2.INTER_AREA)
    inv = s * disp + t
    ok = inv > 1.0 / z_max
    depth = np.where(ok, 1.0 / np.maximum(inv, 1e-9), 0.0).astype(np.float32)
    logd = np.log(np.maximum(depth, 1e-6))
    gx = cv2.Sobel(logd, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(logd, cv2.CV_32F, 0, 1, ksize=3) / 8
    edge = np.hypot(gx, gy) > edge_threshold
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    depth[edge | ~ok] = 0.0
    return depth.astype(np.float16)


def run(scene, model="large", input_size=518, max_error=0.15, edge_threshold=0.05, estimate=None,
        image_dir="images_raw"):
    scene = Path(scene)
    out = scene / "depth"
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} already exists and is not empty: this step does not overwrite")
    out.mkdir(parents=True, exist_ok=True)
    from pycolmap import SceneManager
    with contextlib.redirect_stdout(io.StringIO()):
        sm = SceneManager(str(scene / "sparse/0"))
        sm.load()
    id2idx = {int(p): i for i, p in enumerate(sm.point3D_ids)}
    if estimate is None:
        estimate = estimator(model, input_size)
    rows, errors = [], []
    images = sorted(sm.images.values(), key=lambda im: im.name)
    for k, im in enumerate(images):
        pid = np.asarray(im.point3D_ids)
        ok = np.array([int(p) in id2idx for p in pid], bool) if len(pid) else np.zeros(0, bool)
        X = sm.points3D[[id2idx[int(p)] for p in pid[ok]]] if ok.any() else np.zeros((0, 3))
        z = (X @ im.R().T + im.tvec)[:, 2]
        xy = np.asarray(im.points2D)[ok]
        front = z > 1e-6
        xy, z = xy[front], z[front]
        disp = estimate(scene / image_dir / im.name)
        if len(z) < 50:
            rows.append([im.name, "", "", "", len(z), "no"])
            continue
        s, t, err, n = align(disp, xy, z)
        valid = s > 0 and err <= max_error
        rows.append([im.name, f"{s:.6g}", f"{t:.6g}", f"{err:.4f}", n, "yes" if valid else "no"])
        errors.append(err)
        if valid:
            np.save(out / (Path(im.name).stem + ".npy"), depth_map(disp, s, t, 3.0 * float(z.max()), edge_threshold))
        if (k + 1) % 25 == 0:
            print(f"  depth {k + 1}/{len(images)}", flush=True)
    with open(out / "alignment.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "s", "t", "median_rel_error", "points_used", "valid"])
        w.writerows(rows)
    centers = {im.name: [float(v) for v in im.C()] for im in images[:20]}  # to recognize scale and poses on reuse
    (out / "params.json").write_text(json.dumps(
        {"model": model, "input": input_size, "max_error": max_error, "edge_threshold": edge_threshold,
         "side": SAVE_SIDE, "centers": centers}, indent=1))
    valid_n = sum(r[-1] == "yes" for r in rows)
    return {"images": len(rows), "valid": valid_n,
            "median_error": float(np.median(errors)) if errors else None,
            "worst_error": float(np.max(errors)) if errors else None}


def summary(r):
    e = "" if r["median_error"] is None else (
        f", median relative error on the COLMAP points {100 * r['median_error']:.1f}% "
        f"(worst {100 * r['worst_error']:.1f}%)")
    return [f"valid depth for {r['valid']}/{r['images']} images{e}"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--model", choices=list(ENCODER), default="large")
    ap.add_argument("--input", type=int, default=518, help="short side of the network input (multiple of 14)")
    ap.add_argument("--max-error", type=float, default=0.15)
    ap.add_argument("--edge-threshold", type=float, default=0.05)
    a = ap.parse_args()
    ok, msg = available(a.model)
    if not ok:
        sys.exit(msg)
    print("\n".join(summary(run(a.scene, a.model, a.input, a.max_error, a.edge_threshold))))
