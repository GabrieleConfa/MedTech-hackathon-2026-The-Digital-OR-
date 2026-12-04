"""v2 preprocessing: the same exposure on all images + weights for saturated pixels.

Reads the original frames from SCENE/images_raw/ (the ones used by COLMAP) and writes:

    SCENE/images/          the same images with uniform exposure and white balance
                           (gsplat reads these)
    SCENE/weights/         grayscale PNGs, only for images with saturated pixels:
                           255 = the pixel counts fully in the loss, lower = it counts less
    SCENE/photometry.csv   gain removed from each image, in stops per channel

How it works: every COLMAP 3D point is seen on average by 10-15 images, and it should
have the same color in all of them. In linear light the observed color is
"point color × image gain". The gain of every image (per R, G, B channel) is estimated
with a robust regression in log scale and then removed. The reference is the median
image: darker images are brightened, brighter ones darkened. No CLAHE or per-image
equalization: they would change the colors differently from image to image.

    python tools/v2/photometry.py data/room [--mode channels|exposure|off] [--saturated-weight 0.2]
"""
import argparse
import contextlib
import csv
import io
import os
from pathlib import Path

import cv2
import numpy as np

DARK_THRESHOLD = 0.002  # linear light: below this (~6/255 in sRGB) the color is just noise


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(y):
    y = np.clip(y, 0.0, 1.0)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def read_rgb(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"unreadable image: {p}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_model(model):
    from pycolmap import SceneManager  # rmbrualla's pycolmap (gpu environment)
    with contextlib.redirect_stdout(io.StringIO()):
        sm = SceneManager(str(model))
        sm.load()
    return sm


def observations(sm, raw_dir, sat_threshold):
    """For every observation (image, 3D point): mean linear color in a 5×5 window around the point."""
    id2idx = {int(p): i for i, p in enumerate(sm.point3D_ids)}
    names = sorted(im.name for im in sm.images.values())
    by_name = {im.name: im for im in sm.images.values()}
    I, P, C = [], [], []
    for k, name in enumerate(names):
        im = by_name[name]
        rgb = read_rgb(raw_dir / name)
        H, W = rgb.shape[:2]
        sat = cv2.dilate((rgb.max(2) >= sat_threshold).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        lin = cv2.blur(srgb_to_linear(rgb.astype(np.float32) / 255.0).astype(np.float32), (5, 5))
        pid = np.asarray(im.point3D_ids)
        xy = np.asarray(im.points2D)
        ok = np.array([int(p) in id2idx for p in pid], bool) if len(pid) else np.zeros(0, bool)
        if not ok.any():
            continue
        u = np.clip(np.round(xy[ok, 0]).astype(int), 0, W - 1)
        v = np.clip(np.round(xy[ok, 1]).astype(int), 0, H - 1)
        c = lin[v, u]
        good = ~sat[v, u] & (c.min(1) > DARK_THRESHOLD)
        I.append(np.full(good.sum(), k))
        P.append(np.array([id2idx[int(p)] for p in pid[ok][good]]))
        C.append(c[good])
    return names, np.concatenate(I), np.concatenate(P), np.concatenate(C)


def solve(img, pt, L, n_img, n_pt, rounds=30):
    """L ≈ g[img] + a[pt] (log2), robust: after 5 rounds, drops residuals beyond 3 MAD."""
    w = np.ones_like(L)
    g = np.zeros(n_img)
    for rnd in range(rounds):
        a = np.bincount(pt, w * (L - g[img]), n_pt) / np.maximum(np.bincount(pt, w, n_pt), 1e-9)
        g = np.bincount(img, w * (L - a[pt]), n_img) / np.maximum(np.bincount(img, w, n_img), 1e-9)
        g -= np.median(g)
        if rnd >= 5:
            r = L - g[img] - a[pt]
            s = 1.4826 * np.median(np.abs(r[w > 0])) + 1e-6
            w = (np.abs(r) < 3 * s).astype(np.float64)
    return g, np.bincount(img, w, n_img)


def estimate_gains(sm, raw_dir, mode, sat_threshold):
    """Gain of every image in stops (log2), shape [n_images, 3]. 0 = no correction."""
    names, I, P, C = observations(sm, raw_dir, sat_threshold)
    # only points seen (well) by at least 2 images: the others say nothing about the gain
    n_pt = int(P.max()) + 1
    keep = np.bincount(P, minlength=n_pt)[P] >= 2
    I, P, C = I[keep], P[keep], C[keep]
    g = np.zeros((len(names), 3))
    n_obs = np.bincount(I, minlength=len(names))
    if mode == "exposure":
        Y = C @ np.array([0.2126, 0.7152, 0.0722])
        gl, _ = solve(I, P, np.log2(Y), len(names), n_pt)
        g[:] = gl[:, None]
    else:
        for c in range(3):
            g[:, c], _ = solve(I, P, np.log2(C[:, c]), len(names), n_pt)
    few = n_obs < 30
    g[few] = 0.0  # too few points to trust: image left as it is
    return names, g, n_obs


def apply(raw_dir, out_dir, weights_dir, names, g, sat_threshold, sat_weight, dilate):
    """Writes the corrected images and the weights. Returns the fraction of saturated pixels per image."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    fractions = []
    for name, gi in zip(names, g):
        rgb = read_rgb(raw_dir / name)
        if np.any(gi != 0):
            lin = srgb_to_linear(rgb.astype(np.float32) / 255.0) * (2.0 ** -gi).astype(np.float32)
            out = np.round(linear_to_srgb(lin) * 255.0).astype(np.uint8)
        else:
            out = rgb
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        sat = (rgb.max(2) >= sat_threshold) | (out.max(2) >= sat_threshold)
        fractions.append(float(sat.mean()))
        if sat.any() and sat_weight < 1.0:
            r = max(1, int(round(dilate * max(rgb.shape[:2]))))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            sat = cv2.dilate(sat.astype(np.uint8), k) > 0
            weight = np.where(sat, round(255 * sat_weight), 255).astype(np.uint8)
            cv2.imwrite(str(weights_dir / (Path(name).stem + ".png")), weight)
    return fractions


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def run(scene, mode="channels", sat_threshold=250, sat_weight=0.2, dilate=0.01):
    scene = Path(scene)
    raw_dir, out_dir, weights_dir = scene / "images_raw", scene / "images", scene / "weights"
    for c in (out_dir, weights_dir):
        if c.exists() and any(c.iterdir()):
            raise RuntimeError(f"{c} already exists and is not empty: this step does not overwrite")
    sm = load_model(scene / "sparse/0")
    if mode == "off":
        names = sorted(im.name for im in sm.images.values())
        g, n_obs = np.zeros((len(names), 3)), np.zeros(len(names), int)
    else:
        names, g, n_obs = estimate_gains(sm, raw_dir, mode, sat_threshold)
    fractions = apply(raw_dir, out_dir, weights_dir, names, g, sat_threshold, sat_weight, dilate)
    # images not registered by COLMAP: gsplat does not use them, but they stay for the diagnostics
    for p in sorted(raw_dir.iterdir()):
        if p.name not in set(names) and not (out_dir / p.name).exists():
            link_or_copy(p, out_dir / p.name)
    with open(scene / "photometry.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "stop_r", "stop_g", "stop_b", "observations", "saturated_pixels_pct"])
        for name, gi, n, q in zip(names, g, n_obs, fractions):
            w.writerow([name, *(f"{x:+.3f}" for x in gi), int(n), f"{100 * q:.3f}"])
    lum = g @ np.array([0.2126, 0.7152, 0.0722])
    with_weights = len(list(weights_dir.glob("*.png")))
    order = np.argsort(-np.abs(lum))[:5]
    return {
        "images": len(names),
        "stop_min": float(lum.min()), "stop_max": float(lum.max()),
        "stop_std": float(lum.std()),
        "most_corrected": [(names[i], float(lum[i])) for i in order],
        "images_with_weights": with_weights,
        "uncorrected": int((np.abs(g).sum(1) == 0).sum()) if mode != "off" else len(names),
    }


def summary(r):
    lines = [f"{r['images']} images: exposure corrected from {r['stop_min']:+.2f} to {r['stop_max']:+.2f} stops "
             f"(std. dev. {r['stop_std']:.2f})",
             "most corrected: " + ", ".join(f"{n} {s:+.2f}" for n, s in r["most_corrected"]),
             f"images with saturated pixels (weights/): {r['images_with_weights']}"]
    if r["uncorrected"]:
        lines.append(f"images left as they were (few COLMAP points or --mode off): {r['uncorrected']}")
    return lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--mode", choices=["channels", "exposure", "off"], default="channels",
                    help="channels = exposure and white balance; exposure = exposure only; off = nothing")
    ap.add_argument("--saturation-threshold", type=int, default=250)
    ap.add_argument("--saturated-weight", type=float, default=0.2)
    ap.add_argument("--saturated-dilate", type=float, default=0.01)
    a = ap.parse_args()
    r = run(a.scene, a.mode, a.saturation_threshold, a.saturated_weight, a.saturated_dilate)
    print("\n".join(summary(r)))
