"""Reconstruction diagnostics: images -> COLMAP -> gsplat.

Reads what it finds in the scene folder and prints, stage by stage, the parameters that
tell whether something went wrong and where. At the end it lists the problems found,
from the most upstream to the most downstream: solve them in that order, because an
early error (blurry images, few features) drags along all the following ones.
The meaning of every parameter, the thresholds and what to do when they are out of
range are in docs/PARAMETERS.md.

Usage (from the project folder):
    python tools/diagnostics.py data/room
    python tools/diagnostics.py data/room --results data/room/results_30k
    python tools/diagnostics.py data/room --gpu      # renders all images with the splat (gpu environment only)

Reads, if present: images/  database.db  sparse_raw/*/  sparse/0/  sim3.txt
                   log_*.txt  results*/ (cfg.yml, stats/, renders/, tb/, ply/, ckpts/)
                   results*/stats/curve.jsonl  (training and evaluation error during training:
                   present if training was done with tools/train.py, i.e. by both pipelines)
Writes into SCENE/diagnostics/ (or into --output):
    report.txt         the text printed on screen
    report.json        all the numbers, to compare two runs
    per_image.csv      one row per image
    per_image.png      the same data as a plot, image by image
    training.png       training curves: loss, training and evaluation error (PSNR, SSIM,
                       LPIPS), difference between the two (overfitting), Gaussians, memory, speed
    splat.png          distributions of the final Gaussians: opacity, size, shape

Works in both pixi environments; --gpu and training.png only in "gpu".
"""
import argparse
import contextlib
import csv
import io
import json
import math
import re
import sqlite3
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent.parent
GSPLAT_EXAMPLES = PROJECT / "third_party" / "gsplat" / "examples"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

# ---------------------------------------------------------------------------
# Thresholds: (warning, severe, direction). direction "high" = higher is better.
# They are rules of thumb, not laws: see docs/PARAMETERS.md for where they come from.
# ---------------------------------------------------------------------------
THRESHOLDS = {
    # 1. images
    "long_side_px":              (1200, 800, "high"),
    "portrait_fraction":         (0.5, 1.0, "low"),
    "low_detail_fraction":       (0.10, 0.25, "low"),
    "blurry_fraction":           (0.05, 0.15, "low"),
    "clipping_fraction":         (0.05, 0.15, "low"),
    "exposure_jumps":            (0.02, 0.05, "low"),
    "snr_db":                    (30, 20, "high"),
    "duplicate_fraction":        (0.05, 0.20, "low"),
    "exif_rotation_fraction":    (0.0, 0.0, "low"),
    # 2. features and matching
    "keypoints_median":          (1500, 500, "high"),
    "panoramic_pair_fraction":   (0.25, 0.50, "low"),
    "inliers_median":            (100, 40, "high"),
    "inlier_ratio":              (0.5, 0.3, "high"),
    "neighbors_median":          (10, 4, "high"),
    "graph_components":          (1, 1, "low"),
    # 3-4. COLMAP model
    "registered_fraction":       (0.95, 0.80, "high"),
    "model_count":               (1, 1, "low"),
    "reprojection_error_px":     (1.0, 1.5, "low"),
    "track_length":              (4.0, 3.0, "high"),
    "triangulation_angle_deg":   (4.0, 2.0, "high"),
    "observations_median":       (300, 100, "high"),
    "pixels_after_undistortion": (0.85, 0.70, "high"),
    "fx_fy_ratio":               (0.03, 0.08, "low"),
    "max_jump_over_median":      (5, 10, "low"),
    "gravity_tilt_deg":          (5, 15, "low"),
    # 5. gsplat
    "psnr":                      (25, 20, "high"),
    "ssim":                      (0.85, 0.75, "high"),
    "lpips":                     (0.25, 0.40, "low"),
    "initial_points":            (20000, 5000, "high"),
    "train_val_gap_db":          (3, 6, "low"),
    # 6. splat (.ply)
    "transparent_fraction":      (0.30, 0.50, "low"),
    "giant_fraction":            (0.01, 0.05, "low"),
    "needle_fraction":           (0.15, 0.30, "low"),
    "near_camera_fraction":      (0.02, 0.05, "low"),
    "far_fraction":              (0.05, 0.15, "low"),
    "invalid_values":            (0, 0, "low"),
}

CAMERA_MODELS = {  # COLMAP id -> (name, number of parameters)
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}
GEOMETRIES = {0: "UNDEFINED", 1: "DEGENERATE", 2: "CALIBRATED", 3: "UNCALIBRATED", 4: "PLANAR",
              5: "PANORAMIC", 6: "PLANAR_OR_PANORAMIC", 7: "WATERMARK", 8: "MULTIPLE", 9: "CALIBRATED_RIG"}
VALID_GEOMETRIES = {2, 3, 4, 5, 6, 8, 9}
MAX_IMAGES = 2147483647  # pair_id = id1 * MAX_IMAGES + id2
MIN_INLIERS = 15         # like COLMAP's --TwoViewGeometry.min_num_inliers

SYMBOLS = {"ok": "✓", "warning": "⚠", "severe": "✗", "": "·"}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def num(v, d=0):
    """Number with thousands separator: 1,234.5"""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:,.{d}f}"


def pct(v, d=1):
    return "–" if v is None else num(100 * v, d) + "%"


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def status(key, v):
    if key is None or v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    warn, severe, direction = THRESHOLDS[key]
    if direction == "high":
        return "ok" if v >= warn else "warning" if v >= severe else "severe"
    return "ok" if v <= warn else "warning" if v <= severe else "severe"


def median(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def runs_of(names, chosen):
    """Groups the indices of the chosen names into consecutive runs."""
    groups, cur = [], []
    for i, n in enumerate(names):
        if n in chosen:
            cur.append(i)
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def run_label(names, g):
    return names[g[0]] if len(g) == 1 else f"{names[g[0]]} … {names[g[-1]]}"


class Report:
    def __init__(self):
        self.lines, self.data, self.problems = [], {}, []
        self.sec, self.stage = {}, ""

    def section(self, key, heading):
        self.sec = self.data.setdefault(key, {})
        self.stage = heading.split("  ")[0]
        self.lines += ["", heading, "─" * len(heading)]

    def item(self, key, label, value, text=None, threshold=None, advice=None, st=None):
        self.sec[key] = value
        s = st if st is not None else status(threshold, value)
        self.lines.append(f"  {SYMBOLS[s]} {label:<44} {num(value, 2) if text is None else text}")
        if s in ("warning", "severe") and advice:
            self.problems.append((s, self.stage, f"{label}: {text}", advice))
        return s

    def info(self, text):
        self.lines.append(f"      {text}")

    def problem(self, level, description, advice):
        self.lines.append(f"  {SYMBOLS[level]} {description}")
        self.problems.append((level, self.stage, description, advice))


# ---------------------------------------------------------------------------
# Reading COLMAP models (binary format, the same in COLMAP 3.x and 4.x)
# ---------------------------------------------------------------------------
def _rd(f, fmt):
    fmt = "<" + fmt
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def quat_R(qw, qx, qy, qz):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
        [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
        [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])


def read_model(folder):
    cams, imgs = {}, {}
    with open(folder / "cameras.bin", "rb") as f:
        (n,) = _rd(f, "Q")
        for _ in range(n):
            cid, mid, w, h = _rd(f, "IiQQ")
            if mid not in CAMERA_MODELS:
                sys.exit(f"{folder}: camera model {mid} not handled by this script")
            name, k = CAMERA_MODELS[mid]
            cams[cid] = {"model": name, "id": mid, "w": w, "h": h, "p": np.array(_rd(f, "d" * k))}
    dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
    with open(folder / "images.bin", "rb") as f:
        (n,) = _rd(f, "Q")
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = _rd(f, "IdddddddI")
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            (m,) = _rd(f, "Q")
            p2d = np.frombuffer(f.read(24 * m), dt)
            R, t = quat_R(qw, qx, qy, qz), np.array([tx, ty, tz])
            imgs[iid] = {"name": name.decode(), "cam": cid, "R": R, "t": t, "C": -R.T @ t,
                         "xy": np.stack([p2d["x"], p2d["y"]], 1), "pid": p2d["id"]}
    with open(folder / "points3D.bin", "rb") as f:
        (n,) = _rd(f, "Q")
        pid, xyz, err, track = np.empty(n, np.int64), np.empty((n, 3)), np.empty(n), []
        for i in range(n):
            pid[i], x, y, z, _, _, _, err[i], lt = _rd(f, "QdddBBBdQ")
            xyz[i] = (x, y, z)
            track.append(np.frombuffer(f.read(8 * lt), "<u4")[0::2])
    return {"cams": cams, "imgs": imgs, "pid": pid, "xyz": xyz, "err": err, "track": track}


def project(cam, Xc):
    """COLMAP projection (same convention as the stored 2D points). None if the model is not handled."""
    p, mid = cam["p"], cam["id"]
    x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    k1 = k2 = p1 = p2 = 0.0
    if mid == 0:
        f, cx, cy = p; fx = fy = f
    elif mid == 1:
        fx, fy, cx, cy = p
    elif mid == 2:
        f, cx, cy, k1 = p; fx = fy = f
    elif mid == 3:
        f, cx, cy, k1, k2 = p; fx = fy = f
    elif mid == 4:
        fx, fy, cx, cy, k1, k2, p1, p2 = p
    else:
        return None
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], 1)


def intrinsics(cam):
    """fx, fy, cx, cy and distortion parameters as gsplat uses them (k1, k2, p1, p2)."""
    p, mid = cam["p"], cam["id"]
    if mid in (0, 2, 3, 8, 9):
        fx = fy = p[0]; cx, cy = p[1], p[2]
    else:
        fx, fy, cx, cy = p[:4]
    dist = {2: [p[3], 0, 0, 0], 3: [p[3], p[4], 0, 0], 4: list(p[4:8]), 5: list(p[4:8])}.get(mid, [0, 0, 0, 0])
    return fx, fy, cx, cy, np.array(dist, np.float64)


def find_models(folder):
    if not folder.is_dir():
        return []
    return sorted((d for d in folder.iterdir() if (d / "images.bin").exists()), key=lambda d: natural_key(d.name))


# ---------------------------------------------------------------------------
# 1. Images
# ---------------------------------------------------------------------------
def analyze_images(folder, names, tab, rep):
    rep.section("images", "1. IMAGES  (images/)")
    if not names:
        rep.info("images/ folder missing or empty: skipped")
        return
    print(f"Analyzing {len(names)} images...", file=sys.stderr)
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)  # Immerkær noise estimate
    dims, exif_rot, unreadable, prev = Counter(), [], [], None
    for name in names:
        g = cv2.imread(str(folder / name), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if g is None:
            unreadable.append(name)
            continue
        h, w = g.shape
        dims[(w, h)] += 1
        try:
            with Image.open(folder / name) as im:
                if im.getexif().get(0x0112, 1) not in (0, 1):
                    exif_rot.append(name)
        except Exception:
            pass
        s = 1024 / max(h, w)
        small = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else g
        gf = g.astype(np.float32)
        sigma = math.sqrt(math.pi / 2) * float(np.abs(cv2.filter2D(gf, -1, M)[1:-1, 1:-1]).mean()) / 6
        lum = float(gf.mean())
        mini = cv2.resize(g, (64, max(1, round(64 * h / w))), interpolation=cv2.INTER_AREA).astype(np.float32)
        r = tab[name]
        r.update(width=w, height=h,
                 sharpness=float(cv2.Laplacian(small, cv2.CV_64F).var()),
                 brightness=lum,
                 saturated_pct=100 * float((g >= 250).mean()),
                 black_pct=100 * float((g <= 5).mean()),
                 contrast=float(gf.std()),
                 noise_sigma=sigma,
                 snr_db=20 * math.log10(lum / sigma) if sigma > 0 and lum > 0 else None)
        if prev is not None and prev[0].shape == mini.shape:
            r["diff_from_prev"] = float(np.abs(mini - prev[0]).mean())
            r["brightness_jump"] = abs(lum - prev[1]) / max(prev[1], 1)
        prev = (mini, lum)

    ok = [tab[n] for n in names if "sharpness" in tab[n]]
    n = len(ok)
    rep.item("count", "Images in the folder", len(names), num(len(names)))
    if unreadable:
        rep.problem("severe", f"{len(unreadable)} unreadable images (e.g. {unreadable[0]})",
                    "Redo the extraction/conversion: COLMAP skips them.")
    rep.item("resolutions", "Resolutions (W×H)", {f"{w}x{h}": c for (w, h), c in dims.items()},
             ", ".join(f"{w}×{h} ({c})" for (w, h), c in dims.most_common(4)))
    if len(dims) > 1:
        rep.problem("warning", f"{len(dims)} different resolutions",
                    "With --ImageReader.single_camera 1 COLMAP uses one camera for all of them: "
                    "images from different lenses or sizes must be separated or made equal.")
    side = median([max(r["width"], r["height"]) for r in ok])
    rep.item("long_side_px", "Long side (median)", side, f"{num(side)} px", "long_side_px",
             "Use larger images/frames (long side ~1600 px or more): more SIFT features, more points, sharper splat.")
    portrait = sum(r["height"] > r["width"] for r in ok) / n
    rep.item("portrait_fraction", "Portrait images", portrait, pct(portrait), "portrait_fraction",
             "Film in landscape: a wider horizontal field of view = more overlap between nearby images "
             "while moving along the room.")
    rep.item("exif_rotation_fraction", "Images rotated only in EXIF", len(exif_rot) / n,
             f"{len(exif_rot)}" + (f" (e.g. {exif_rot[0]})" if exif_rot else ""), "exif_rotation_fraction",
             "COLMAP and gsplat ignore the EXIF tag: rotate the pixels with PIL's ImageOps.exif_transpose.")

    names_ok = [nm for nm in names if "sharpness" in tab[nm]]
    sh = np.array([tab[nm]["sharpness"] for nm in names_ok])
    med = float(np.median(sh))
    for i, nm in enumerate(names_ok):
        # relative to nearby images (same subject): tells motion blur apart from a smooth wall
        win = sh[max(0, i - 5): i + 6] if len(sh) >= 11 else sh
        rel = float(sh[i] / max(np.median(win), 1e-9))
        tab[nm].update(sharpness_rel_neighbors=rel, low_detail=int(sh[i] < 0.5 * med), blurry=int(rel < 0.5))
    low = [nm for nm in names_ok if tab[nm]["low_detail"]]
    blurry = [nm for nm in names_ok if tab[nm]["blurry"]]
    rep.item("sharpness_median", "Sharpness (Laplacian variance, median)", med,
             f"{num(med)}  (min {num(float(sh.min()))}, max {num(float(sh.max()))})")
    rep.item("low_detail_fraction", "Images with little detail (< 50% of median)", len(low) / n,
             f"{len(low)} ({pct(len(low) / n)})", "low_detail_fraction",
             "Blurry, out-of-focus images or smooth surfaces: COLMAP finds no points there. Film more slowly "
             "and with something recognizable in the frame.")
    if low:
        groups = runs_of(names, set(low))
        rep.info("where: " + ", ".join(run_label(names, g) for g in groups[:8]) + (" …" if len(groups) > 8 else ""))
    rep.item("blurry_fraction", "Blurry images (< 50% of the 10 nearby)", len(blurry) / n,
             f"{len(blurry)} ({pct(len(blurry) / n)})", "blurry_fraction",
             "Remove the blurry images or film again: move more slowly, more light, short shutter time.")
    if blurry:
        rep.info("which: " + ", ".join(blurry[:10]) + (" …" if len(blurry) > 10 else ""))

    lum = np.array([r["brightness"] for r in ok])
    lum_var = float(lum.std() / max(lum.mean(), 1))
    rep.item("brightness_mean", "Mean brightness (0–255)", float(lum.mean()),
             f"{num(float(lum.mean()))}  (min {num(float(lum.min()))}, max {num(float(lum.max()))})")
    rep.item("brightness_variation", "Brightness variation between images (std/mean)", lum_var, pct(lum_var))
    jumps = [nm for nm in names_ok if tab[nm].get("brightness_jump", 0) > 0.15]
    rep.item("exposure_jumps", "Exposure jumps (> 15% between nearby images)", len(jumps) / n,
             f"{len(jumps)}", "exposure_jumps",
             "Exposure changes suddenly from one image to the next: lock AE "
             "(or you walk from a dark room into a bright one: then it is normal).")
    if jumps:
        rep.info("which: " + ", ".join(jumps[:10]) + (" …" if len(jumps) > 10 else ""))
    clip = [r["saturated_pct"] + r["black_pct"] > 5 for r in ok]
    rep.item("clipping_fraction", "Images with > 5% saturated or black pixels", sum(clip) / n,
             f"{sum(clip)} ({pct(sum(clip) / n)})  · saturated median {num(median([r['saturated_pct'] for r in ok]), 2)}%,"
             f" black median {num(median([r['black_pct'] for r in ok]), 2)}%", "clipping_fraction",
             "Avoid windows/lamps against the light and dark areas: there are no reliable features or colors there.")
    rep.item("contrast_median", "Contrast (std of gray levels, median)", median([r["contrast"] for r in ok]),
             num(median([r["contrast"] for r in ok]), 1))
    snr = median([r["snr_db"] for r in ok])
    rep.item("noise_sigma", "Estimated noise σ (median, 0–255)", median([r["noise_sigma"] for r in ok]),
             num(median([r["noise_sigma"] for r in ok]), 2))
    rep.item("snr_db", "Image SNR (median)", snr, f"{num(snr, 1)} dB  (worst {num(min(r['snr_db'] or 99 for r in ok), 1)} dB)",
             "snr_db", "Noisy images: more light in the room, no night mode, lower ISO.")
    diff = [r["diff_from_prev"] for r in ok if "diff_from_prev" in r]
    if diff:
        dup = sum(d < 1.5 for d in diff)
        md = float(np.median(diff))
        rep.item("duplicate_fraction", "Images almost identical to the previous one", dup / n, f"{dup} ({pct(dup / n)})",
                 "duplicate_fraction",
                 "Camera standing still: useless frames that unbalance training. Remove the duplicates or lower fps.")
        big = sum(d > 3 * md and d > 20 for d in diff)
        rep.item("jumps_between_images", "Large jumps between consecutive images (> 3× median)", big,
                 f"{big}  (median difference {num(md, 1)})")
        if big > 0.05 * n:
            rep.problem("warning", f"{big} large jumps between consecutive images",
                        "The camera moves too much from one frame to the next: increase fps or move more slowly.")


# ---------------------------------------------------------------------------
# 2. Features and matching (database.db)
# ---------------------------------------------------------------------------
def analyze_database(db, folder_names, tab, rep):
    rep.section("colmap_features", "2. COLMAP: FEATURES AND MATCHING  (database.db)")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    id2name = dict(con.execute("SELECT image_id, name FROM images"))
    kp = {id2name[i]: r for i, r in con.execute("SELECT image_id, rows FROM keypoints") if i in id2name}
    cams = con.execute("SELECT camera_id, model, width, height, prior_focal_length FROM cameras").fetchall()
    m = np.array(con.execute("SELECT pair_id, rows FROM matches").fetchall(), np.int64).reshape(-1, 2)
    g = np.array(con.execute("SELECT pair_id, rows, config FROM two_view_geometries").fetchall(), np.int64).reshape(-1, 3)
    con.close()
    n = len(id2name)

    rep.item("images_in_database", "Images in the database", n, num(n))
    missing = set(folder_names) - set(id2name.values())
    if folder_names and missing:
        rep.problem("warning", f"{len(missing)} images of the folder are not in the database",
                    "Images added after feature_extractor: redo COLMAP from scratch (delete database.db).")
    models = Counter(CAMERA_MODELS.get(c[1], ("?",))[0] for c in cams)
    rep.item("cameras", "Cameras in the database", len(cams), f"{len(cams)}  ({', '.join(models)})")
    if len(cams) > 1:
        rep.problem("warning", f"{len(cams)} different cameras",
                    "Use --ImageReader.single_camera 1 if the same lens was always used.")
    exif = any(c[4] for c in cams)
    rep.item("focal_from_exif", "Focal length known from EXIF", exif, "yes" if exif else
             "no (COLMAP starts from 1.2 × long side and estimates it: normal for video frames)")

    k = np.array([kp.get(nm, 0) for nm in id2name.values()])
    for nm in id2name.values():
        tab[nm]["keypoints"] = int(kp.get(nm, 0))
    rep.item("keypoints_median", "SIFT features per image (median)", float(np.median(k)),
             f"{num(float(np.median(k)))}  (min {num(int(k.min()))}, 10th perc. {num(float(np.percentile(k, 10)))})",
             "keypoints_median",
             "Few features: larger, sharper images with more texture (colored tape on smooth surfaces).")
    few = [nm for nm in id2name.values() if kp.get(nm, 0) < 300]
    if few:
        rep.info(f"{len(few)} images with fewer than 300 features (e.g. {', '.join(sorted(few, key=natural_key)[:5])})")

    tested = len(m)
    kind = "exhaustive" if tested >= n * (n - 1) // 2 else "sequential/vocab tree (not all pairs)"
    rep.item("pairs_tested", "Image pairs compared", tested, f"{num(tested)}  ({kind})")
    id2 = g[:, 0] % MAX_IMAGES
    id1 = g[:, 0] // MAX_IMAGES
    valid = np.isin(g[:, 2], list(VALID_GEOMETRIES)) & (g[:, 1] >= MIN_INLIERS)
    nv = int(valid.sum())
    rep.item("pairs_verified", f"Verified pairs (≥ {MIN_INLIERS} inliers)", nv,
             f"{num(nv)}  ({pct(nv / max(tested, 1))} of those compared)")
    conf = Counter(int(c) for c in g[valid, 2])
    rep.item("geometry_types", "Geometry type of the verified pairs",
             {GEOMETRIES[c]: v for c, v in conf.items()},
             ", ".join(f"{GEOMETRIES[c]} {pct(v / max(nv, 1), 0)}" for c, v in conf.most_common()))
    wm = int((g[:, 2] == 7).sum())
    if wm:
        rep.info(f"{wm} pairs rejected as WATERMARK (text/fixed borders overlaid on the images?)")
    pan = (conf.get(5, 0) + conf.get(6, 0)) / max(nv, 1)
    rep.item("panoramic_pair_fraction", "Pairs without parallax (PANORAMIC/PLANAR_OR_PAN.)", pan, pct(pan),
             "panoramic_pair_fraction",
             "Many pairs explained by a pure rotation: the camera turned on the spot without moving, "
             "or only flat walls are in view. Move 30–50 cm between images.")
    if nv:
        inl = g[valid, 1]
        rep.item("inliers_median", "Inliers per verified pair (median)", float(np.median(inl)),
                 num(float(np.median(inl))), "inliers_median",
                 "Few reliable correspondences between nearby images: more overlap, more features.")
        raw_matches = dict(map(tuple, m))
        q = np.array([r / raw_matches[p] for p, r in g[valid, :2] if raw_matches.get(p)])
        rep.item("inlier_ratio", "Inliers / raw matches (median)", float(np.median(q)) if len(q) else None,
                 pct(float(np.median(q))) if len(q) else "–", "inlier_ratio",
                 "Many wrong matches: repetitive surfaces (tiles, grids) or reflections.")

    # graph of the verified pairs: neighbors per image and connected components
    neighbors, inliers_total, n_pan = defaultdict(set), defaultdict(int), defaultdict(int)
    parent = {i: i for i in id2name}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, r, c in zip(id1[valid], id2[valid], g[valid, 1], g[valid, 2]):
        a, b = int(a), int(b)
        if a not in parent or b not in parent:
            continue
        neighbors[a].add(b); neighbors[b].add(a)
        inliers_total[a] += int(r); inliers_total[b] += int(r)
        if c in (5, 6):
            n_pan[a] += 1; n_pan[b] += 1
        parent[root(a)] = root(b)
    for i, nm in id2name.items():
        tab[nm]["neighbors"] = len(neighbors[i])
        tab[nm]["inliers_total"] = inliers_total[i]
        tab[nm]["no_parallax_pairs_pct"] = 100 * n_pan[i] / len(neighbors[i]) if neighbors[i] else None
    nnb = np.array([len(neighbors[i]) for i in id2name])
    rep.item("neighbors_median", "Images connected to each image (median)", float(np.median(nnb)),
             f"{num(float(np.median(nnb)))}  (min {int(nnb.min())})", "neighbors_median",
             "Every image must see the same points as many others: more overlap (~70%).")
    isolated = [nm for i, nm in id2name.items() if not neighbors[i]]
    weak = [nm for i, nm in id2name.items() if 0 < len(neighbors[i]) < 3]
    rep.item("isolated_images", "Images without any verified pair", len(isolated),
             f"{len(isolated)}" + (f" (e.g. {', '.join(sorted(isolated, key=natural_key)[:4])})" if isolated else ""))
    rep.item("weak_images", "Images with 1–2 verified pairs", len(weak), str(len(weak)))
    comp = Counter(root(i) for i in id2name if neighbors[i])
    sizes = sorted(comp.values(), reverse=True)
    rep.item("graph_components", "Groups of images not connected to each other", len(sizes),
             f"{len(sizes)}  (sizes: {', '.join(map(str, sizes[:6]))})", "graph_components",
             "The images form groups that do not see each other: COLMAP cannot join them. "
             "Images connecting the areas are needed.")


# ---------------------------------------------------------------------------
# 3. Mapper: how many models and which images were lost
# ---------------------------------------------------------------------------
def read_log(p):
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


def analyze_mapper(scene, raw, final, names, tab, rep, provisional=False):
    rep.section("colmap_mapper", "3. COLMAP: RECONSTRUCTION  (mapper)")
    if not raw and final is None:
        rep.info("no COLMAP model found: skipped")
        return
    sizes = []
    for d, mod in raw:
        names_mod = {im["name"] for im in mod["imgs"].values()}
        sizes.append((len(names_mod), d, names_mod))
        rep.info(f"{d.relative_to(scene)}: {num(len(names_mod))} images, {num(len(mod['pid']))} points")
        for nm in names_mod:
            tab[nm]["raw_model"] = "+".join(filter(None, [tab[nm].get("raw_model"), d.name]))
    if raw:
        n_max, d_max, set_max = max(sizes, key=lambda x: x[0])
        names_fin = {im["name"] for im in final["imgs"].values()} if final is not None else set_max
        # images that are only in a secondary model: lost for gsplat because the scene split
        lost = set().union(*(s for _, _, s in sizes)) - names_fin
        tot = max(len(names), 1)
        if len(raw) == 1:
            st = "ok"
        elif not lost:
            st = ""
        else:
            st = "severe" if len(lost) > 0.05 * tot else "warning"
        rep.item("model_count", "Models produced by the mapper", len(raw), str(len(raw)), st=st)
        if len(raw) > 1 and not lost:
            rep.info("the extra models are failed attempts with images already in the main model: they can be ignored")
        rep.item("images_in_other_models", "Images only in another model", len(lost), str(len(lost)),
                 st="" if not lost else st,
                 advice="The scene split: these images do not enter training. Images connecting "
                 "the areas are needed, then redo COLMAP.")
        if d_max.name != "0":
            rep.info(f"the largest model is {d_max.relative_to(scene)}, not 0/: "
                     "the pipeline uses the largest one (plain gsplat only reads sparse/0)")
        if final is not None and not provisional:
            if len(names_fin) < n_max:
                rep.problem("severe", f"the model used by gsplat has {len(names_fin)} images, "
                            f"but {d_max.relative_to(scene)} has {n_max}",
                            f"Start again from {d_max.relative_to(scene)} for the upright and scale steps.")
            else:
                rep.item("right_model", "gsplat uses the largest model", True, "yes", st="ok")

    log = read_log(scene / "log_mapper.txt")
    if log:
        reasons = Counter(re.findall(r"Discarding reconstruction due to ([^\n]+)", log))
        rep.item("discarded_reconstructions", "Reconstruction attempts discarded", sum(reasons.values()),
                 f"{sum(reasons.values())}  (" + ", ".join(f"{k}: {v}" for k, v in reasons.items()) + ")" if reasons else "0")
        nreg = log.count("Could not register")
        rep.item("failed_registrations", "Failed attempts to add an image", nreg, num(nreg))
        if "Relaxing the initialization constraints" in log:
            rep.info("COLMAP had to relax its constraints to find the initial pair "
                     "(there are few 'good' starting pairs)")


# ---------------------------------------------------------------------------
# 4. Final model (the one gsplat reads)
# ---------------------------------------------------------------------------
def analyze_model(scene, folder, mod, names, tab, rep, provisional=False):
    if provisional:
        rep.section("colmap_model", f"4. LARGEST MODEL  ({folder.relative_to(scene)}: sparse/0 does not exist yet)")
    else:
        rep.section("colmap_model", f"4. FINAL MODEL  ({folder.relative_to(scene)}, used by gsplat)")
    imgs, xyz = mod["imgs"], mod["xyz"]
    names_mod = {im["name"] for im in imgs.values()}
    for nm in names:
        tab[nm]["registered"] = int(nm in names_mod)
    tot = len(names) or len(imgs)
    q = len(names_mod & set(names)) / tot if names else 1.0
    rep.item("registered_images", "Images registered", len(imgs), f"{num(len(imgs))} / {num(tot)}  ({pct(q)})")
    rep.item("registered_fraction", "Fraction of images used", q, pct(q), "registered_fraction",
             "Discarded images do not enter training: in those areas the splat will be empty or wrong.")
    discarded = set(names) - names_mod
    if discarded:
        groups = runs_of(names, discarded)
        sh_med = median([tab[n].get("sharpness") for n in names]) or 1
        kp_med = median([tab[n].get("keypoints") for n in names]) or 1
        rep.info(f"discarded images ({len(discarded)}), in {len(groups)} groups. For each group, relative to the median:")
        for gr in groups[:12]:
            nm_gr = [names[i] for i in gr]
            sh = median([tab[n].get("sharpness") for n in nm_gr])
            kp = median([tab[n].get("keypoints") for n in nm_gr])
            nb = median([tab[n].get("neighbors") for n in nm_gr])
            pan = median([tab[n].get("no_parallax_pairs_pct") for n in nm_gr])
            other = [tab[n]["raw_model"] for n in nm_gr if "raw_model" in tab[n]]
            rep.info(f"  {run_label(names, gr):<28} {len(gr):>3} images · sharpness "
                     f"{num(sh / sh_med if sh else None, 2)}× · features {num(kp / kp_med if kp else None, 2)}× · "
                     f"neighbors {num(nb)} · no parallax {num(pan)}%" + (f" · in model {other[0]}" if other else ""))
        if len(groups) > 12:
            rep.info(f"  … {len(groups) - 12} more groups (see per_image.csv)")

    rep.item("points_3d", "3D points", len(xyz), num(len(xyz)))
    rep.item("reprojection_error_px", "Reprojection error (mean)", float(mod["err"].mean()),
             f"{num(float(mod['err'].mean()), 3)} px", "reprojection_error_px",
             "Inaccurate poses or calibration: blurry images, rolling shutter, different lenses, wrong camera model.")
    tl = np.array([len(t) for t in mod["track"]])
    rep.item("track_length", "Images that see each point (mean)", float(tl.mean()),
             f"{num(float(tl.mean()), 2)}  (median {num(float(np.median(tl)))})", "track_length",
             "Each point is seen by few images: unreliable points. More overlap.")

    # error and observations image by image
    order = np.argsort(mod["pid"])
    pid_sorted = mod["pid"][order]
    all_depths = []
    for im in imgs.values():
        r = tab[im["name"]]
        obs = im["pid"] >= 0
        r["observations_3d"] = int(obs.sum())
        if not obs.any():
            continue
        pos = order[np.searchsorted(pid_sorted, im["pid"][obs])]
        Xc = xyz[pos] @ im["R"].T + im["t"]
        r["median_depth"] = float(np.median(Xc[:, 2]))
        all_depths.append(r["median_depth"])
        uv = project(mod["cams"][im["cam"]], Xc)
        if uv is not None:
            r["reprojection_error_px"] = float(np.linalg.norm(uv - im["xy"][obs], axis=1).mean())
    obs = [tab[im["name"]]["observations_3d"] for im in imgs.values()]
    rep.item("observations_median", "3D points seen by each image (median)", median(obs),
             f"{num(median(obs))}  (min {num(min(obs))})", "observations_median",
             "The images see few points: the pose is weakly constrained.")
    err_img = sorted(((tab[im["name"]].get("reprojection_error_px", 0), im["name"]) for im in imgs.values()), reverse=True)
    if err_img and err_img[0][0]:
        rep.info("highest error: " + ", ".join(f"{n} {num(e, 2)} px" for e, n in err_img[:4]))

    # triangulation angle
    C = {iid: im["C"] for iid, im in imgs.items()}
    rng = np.random.default_rng(0)
    picked = rng.choice(len(xyz), min(len(xyz), 30000), replace=False) if len(xyz) else []
    angles = []
    for i in picked:
        ids = np.unique(mod["track"][i])
        if len(ids) < 2:
            continue
        v = xyz[i] - np.array([C[j] for j in ids if j in C])
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        angles.append(math.degrees(math.acos(min(1.0, max(-1.0, float((v @ v.T).min()))))))
    if angles:
        a = np.array(angles)
        rep.item("triangulation_angle_deg", "Triangulation angle (median)", float(np.median(a)),
                 f"{num(float(np.median(a)), 1)}°  ({pct(float((a < 2).mean()), 0)} of the points below 2°)",
                 "triangulation_angle_deg",
                 "Little parallax: the images that see the same point are too close or rotate on the spot. "
                 "Move more between images, walk around the objects.")

    # intrinsics
    for cid, cam in mod["cams"].items():
        fx, fy, cx, cy, dist = intrinsics(cam)
        w, h = cam["w"], cam["h"]
        fov_h, fov_v = (math.degrees(2 * math.atan(w / (2 * fx))), math.degrees(2 * math.atan(h / (2 * fy))))
        rep.item(f"camera_{cid}", f"Camera {cid}: {cam['model']} {w}×{h}",
                 {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "params": cam["p"].tolist()},
                 f"fx {num(fx, 1)}  fy {num(fy, 1)}  cx {num(cx, 1)}  cy {num(cy, 1)}")
        rep.info(f"field of view {num(fov_h, 1)}° × {num(fov_v, 1)}° (horiz. × vert.) · distortion "
                 + " ".join(f"{n}={v:+.3f}" for n, v in zip(("k1", "k2", "p1", "p2"), dist)))
        ratio = abs(fx / fy - 1)
        rep.item("fx_fy_ratio", "  |fx/fy − 1|", ratio, pct(ratio), "fx_fy_ratio",
                 "fx and fy very different: unstable calibration. Try --ImageReader.camera_model SIMPLE_RADIAL.")
        off = max(abs(cx - w / 2) / w, abs(cy - h / 2) / h)
        if off > 0.05:
            rep.problem("warning", f"optical center shifted by {pct(off, 0)} from the image center",
                        "Suspicious calibration: cropped images or different lenses?")
        if cam["id"] in (2, 3, 4):  # like gsplat: undistortion and crop
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            _, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0)
            kept = roi[2] * roi[3] / (w * h)
            rep.item("pixels_after_undistortion", "  Pixels kept by gsplat after undistortion", kept,
                     f"{pct(kept)}  (crop {roi[2]}×{roi[3]})", "pixels_after_undistortion",
                     "Large estimated distortion: gsplat crops the borders a lot. If the phone lens is not "
                     "wide-angle, try SIMPLE_RADIAL or PINHOLE.")

    # trajectory: images in name order
    seq = sorted(imgs.values(), key=lambda im: natural_key(im["name"]))
    if len(seq) > 2:
        steps = np.array([np.linalg.norm(b["C"] - a["C"]) for a, b in zip(seq, seq[1:])])
        rot = np.array([math.degrees(math.acos(min(1, max(-1, (np.trace(b["R"] @ a["R"].T) - 1) / 2))))
                        for a, b in zip(seq, seq[1:])])
        for a, b, p, r in zip(seq, seq[1:], steps, rot):
            tab[b["name"]]["step_from_prev"] = float(p)
            tab[b["name"]]["rotation_from_prev_deg"] = float(r)
        mp = float(np.median(steps))
        rep.item("path", "Camera path (model units)", float(steps.sum()),
                 f"{num(float(steps.sum()), 2)}  · median step {num(mp, 3)} · median rotation {num(float(np.median(rot)), 1)}°")
        # jumps only between truly consecutive images: where discarded images are missing the jump is expected
        pos = {n: i for i, n in enumerate(names)}
        cons = np.array([pos.get(b["name"], -9) - pos.get(a["name"], -9) == 1 for a, b in zip(seq, seq[1:])])
        if not names:
            cons[:] = True
        if cons.any() and mp > 0:
            pc = np.where(cons, steps, 0)
            i_max = int(pc.argmax())
            jump = float(pc[i_max] / mp)
            rep.item("max_jump_over_median", "Longest / median step (consecutive images)", jump,
                     f"{num(jump, 1)}×  (between {seq[i_max]['name']} and {seq[i_max + 1]['name']})", "max_jump_over_median",
                     "Two consecutive images with very distant positions: wrong pose. "
                     "Check the images in colmap gui, then remove them with --exclude.")
        on_spot = int(((rot > 5) & (steps < 0.25 * mp)).sum())
        rep.item("rotations_on_the_spot", "Steps rotating > 5° without moving", on_spot, str(on_spot))
        if on_spot > 0.1 * len(steps):
            rep.problem("warning", f"{on_spot} steps rotate without moving",
                        "Turning on the spot gives no parallax: move 30–50 cm between images.")

    # scene: size, scale, gravity
    if len(xyz):
        lo, hi = np.percentile(xyz, 2, 0), np.percentile(xyz, 98, 0)
        rep.item("scene_size", "Extent of the points (2nd–98th perc., X×Y×Z)", (hi - lo).tolist(),
                 " × ".join(num(float(v), 2) for v in hi - lo))
        cc = np.array([im["C"] for im in imgs.values()])
        dist_c = np.linalg.norm(xyz - cc.mean(0), axis=1)
        far = float((dist_c > 5 * np.percentile(dist_c, 90)).mean())
        rep.item("far_points", "Very distant 3D points (> 5× the 90th perc.)", far, pct(far, 2))
    if provisional:
        rep.info("vertical and meters are checked after the upright and scale steps (when sparse/0 exists)")
        return all_depths
    sim3 = scene / "sim3.txt"
    if sim3.exists():
        rows = [r.split() for r in sim3.read_text().splitlines() if r.strip()]
        s = float(rows[-1][0]) if rows else None
        if s is not None and abs(s - 1) < 1e-9:
            rep.problem("severe", "sim3.txt has scale 1: the model is NOT in meters",
                        "Expected without --aruco (v2) or --scale (v1). For meters: film with ArUco markers "
                        "and use --aruco.")
        else:
            rep.item("sim3_scale", "Scale applied (sim3.txt)", s, f"{num(s, 5)}  → 1 unit = 1 m")
    else:
        rep.info("sim3.txt missing: the model is probably not in meters")
    down = np.mean([im["R"][1] for im in imgs.values()], 0)
    down /= np.linalg.norm(down)
    ang_up = math.degrees(math.acos(min(1, max(-1, -down[1]))))   # Y up: the images' "down" is -Y
    ang_down = math.degrees(math.acos(min(1, max(-1, down[1]))))  # COLMAP convention: down = +Y
    if ang_up <= ang_down:
        rep.item("gravity_tilt_deg", "Vertical: Y up, tilt", ang_up, f"{num(ang_up, 1)}°",
                 "gravity_tilt_deg",
                 "The scene is tilted: redo model_orientation_aligner (try the other --method).")
    else:
        rep.item("gravity_tilt_deg", "Vertical: Y DOWN, tilt", ang_down, f"{num(ang_down, 1)}°",
                 "gravity_tilt_deg", "The scene is tilted: redo model_orientation_aligner.")
        rep.problem("warning", "Y points down (COLMAP convention)",
                    "The 180° rotation about X of the upright step is missing: viewers will show the scene upside down.")
    return all_depths


# ---------------------------------------------------------------------------
# 5-6. gsplat
# ---------------------------------------------------------------------------
def _value(v):
    v = v.strip()
    if v in ("true", "false"):
        return v == "true"
    if v in ("null", ""):
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v.strip("'\"")


def read_cfg(p):
    """gsplat's cfg.yml without PyYAML (it contains python tags that yaml.safe_load rejects)."""
    cfg, block = {}, None
    for line in p.read_text().splitlines():
        m = re.match(r"^(\s*)(\w+):\s*(.*)$", line)
        if not m:
            continue
        indent, k, v = m.groups()
        if indent and block:
            cfg[block][k] = _value(v)
            continue
        block = None
        if v.startswith("!!python/object:"):
            cfg[k] = {"_type": v.split(":", 1)[1].rsplit(".", 1)[-1]}
            block = k
        else:
            cfg[k] = _value(v)
    return cfg


def latest(folder, pattern):
    best = None
    for p in folder.glob(pattern.replace("{n}", "*")):
        m = re.search(pattern.replace("{n}", r"(\d+)").replace("*", ".*"), p.name)
        if m and (best is None or int(m.group(1)) > best[0]):
            best = (int(m.group(1)), p)
    return best


def find_results(scene):
    return sorted((d for d in scene.iterdir() if d.is_dir() and (d / "cfg.yml").exists()),
                  key=lambda d: (d / "cfg.yml").stat().st_mtime)


def analyze_gsplat(scene, run, final, tab, rep, all_runs):
    rep.section("gsplat", f"5. GSPLAT: TRAINING  ({run.relative_to(scene)})")
    if len(all_runs) > 1:
        rep.info("all runs found:")
        for d in all_runs:
            c = read_cfg(d / "cfg.yml")
            v = latest(d / "stats", "val_step{n}.json")
            s = json.loads(v[1].read_text()) if v else {}
            rep.info(f"  {d.name:<16} steps {num(c.get('max_steps')):>7} · PSNR {num(s.get('psnr'), 2):>6} · "
                     f"SSIM {num(s.get('ssim'), 3):>6} · LPIPS {num(s.get('lpips'), 3):>6} · Gaussians {num(s.get('num_GS'))}")
    cfg = read_cfg(run / "cfg.yml")
    strat = cfg.get("strategy") or {}
    kind = {"MCMCStrategy": "mcmc", "DefaultStrategy": "default"}.get(strat.get("_type"), strat.get("_type"))
    rep.item("configuration", "Configuration",
             {k: cfg.get(k) for k in ("max_steps", "data_factor", "test_every", "sh_degree", "init_type",
                                      "normalize_world_space", "antialiased", "pose_opt", "app_opt",
                                      "use_bilateral_grid", "random_bkgd")} | {"strategy": kind, "cap_max": strat.get("cap_max")},
             f"{kind} · {num(cfg.get('max_steps'))} steps · cap-max {num(strat.get('cap_max'))} · "
             f"data-factor {cfg.get('data_factor')} · test-every {cfg.get('test_every')} · sh {cfg.get('sh_degree')}")
    if cfg.get("normalize_world_space"):
        rep.problem("severe", "normalize_world_space enabled",
                    "gsplat moved and rescaled the scene: the meters are lost. Train again with "
                    "--no-normalize-world-space.")
    if cfg.get("antialiased"):
        rep.problem("warning", "training with --antialiased",
                    "Most viewers (e.g. the Unity plugin) draw Gaussians the classic way: remove --antialiased.")
    if cfg.get("pose_opt") or cfg.get("app_opt") or cfg.get("use_bilateral_grid"):
        rep.info("pose_opt/app_opt/bilateral_grid enabled: the exported splat does not contain these corrections")

    te = cfg.get("test_every") or 8
    val_names = []
    if final is not None:
        names_g = sorted(im["name"] for im in final["imgs"].values())  # same order as gsplat
        val_names = [n for i, n in enumerate(names_g) if i % te == 0]
        for i, n in enumerate(names_g):
            tab[n]["split"] = "val" if i % te == 0 else "train"
        rep.item("split", "Images for training / for evaluation", [len(names_g) - len(val_names), len(val_names)],
                 f"{len(names_g) - len(val_names)} / {len(val_names)}  (one every {te} held out)")
        if cfg.get("init_type", "sfm") == "sfm":
            npt = len(final["xyz"])
            rep.item("initial_points", "Initial Gaussians (COLMAP points)", npt, num(npt), "initial_points",
                     "Few starting points: the splat starts poor. More features (larger and sharper images).")

    v = latest(run / "stats", "val_step{n}.json")
    if v:
        s = json.loads(v[1].read_text())
        rep.item("eval_step", "Evaluation at step", v[0] + 1, num(v[0] + 1))
        rep.item("psnr", "PSNR on the evaluation images", s.get("psnr"), f"{num(s.get('psnr'), 2)} dB", "psnr",
                 "The images rendered by the splat look little like the real ones: check stages 1–4 first.")
        rep.item("ssim", "SSIM", s.get("ssim"), num(s.get("ssim"), 4), "ssim",
                 "Image structure not faithful (edges, texture).")
        rep.item("lpips", "LPIPS (lower is better)", s.get("lpips"), num(s.get("lpips"), 3), "lpips",
                 "Perceptually different images: blurry or with artifacts.")
        t = s.get("ellipse_time")
        if t:
            rep.item("render_s", "Render time per image (gsplat)", t, f"{num(t * 1000, 1)} ms  (~{num(1 / t)} fps)")
        ngs = s.get("num_GS")
        rep.item("num_gaussians", "Final Gaussians", ngs, num(ngs))
        cap = strat.get("cap_max")
        if cap and ngs:
            rep.info(f"{pct(ngs / cap)} of the cap-max limit" +
                     (": limit reached, raise cap-max if memory allows it" if ngs >= 0.98 * cap else ""))
    tr = latest(run / "stats", "train_step{n}_rank0.json")
    if tr:
        s = json.loads(tr[1].read_text())
        rep.item("gpu_memory_gb", "Maximum GPU memory", s.get("mem"), f"{num(s.get('mem'), 2)} GB")
        rep.item("training_time_s", "Training time", s.get("ellipse_time"), f"{num(s.get('ellipse_time') / 60, 1)} min")

    # PSNR image by image from the saved evaluation images (real image on the left, render on the right)
    psnr_val = {}
    if v:
        step = v[0]
        rend = sorted((run / "renders").glob(f"val_step{step}_*.png"))
        if rend and len(rend) == len(val_names):
            for p, name in zip(rend, val_names):
                c = cv2.imread(str(p))
                w = c.shape[1] // 2
                mse = float(np.mean((c[:, :w].astype(np.float32) - c[:, w:2 * w].astype(np.float32)) ** 2)) / 255 ** 2
                psnr_val[name] = -10 * math.log10(max(mse, 1e-10))
                tab[name]["psnr_val"] = psnr_val[name]
            pv = sorted(psnr_val.items(), key=lambda x: x[1])
            rep.item("psnr_val_min", "PSNR of the worst evaluation image", pv[0][1],
                     f"{num(pv[0][1], 2)} dB ({pv[0][0]}) · best {num(pv[-1][1], 2)} dB")
            rep.info("worst: " + ", ".join(f"{n} {num(x, 1)}" for n, x in pv[:5]))
        elif rend:
            rep.info(f"{len(rend)} renders but {len(val_names)} evaluation images: the COLMAP model changed "
                     "after training, image-by-image PSNR skipped")
    rep.info("note: the evaluation images are interleaved with the training ones (same path): the PSNR "
             "measures nearby views, not points far from the path")
    return cfg, psnr_val


def tensorboard_curves(run):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    if not (run / "tb").is_dir():
        return None
    ea = EventAccumulator(str(run / "tb"), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    return {t: np.array([(e.step, e.value, e.wall_time) for e in ea.Scalars(t)]) for t in tags}


def read_curve(run):
    """stats/curve.jsonl written by tools/train.py: one line per evaluation during training."""
    p = run / "stats" / "curve.jsonl"
    if not p.is_file():
        return None
    rows = [json.loads(r) for r in p.read_text().splitlines() if r.strip()]
    return rows or None


def analyze_curve(curve, rep):
    rep.section("curve", "5c. GSPLAT: TRAINING AND EVALUATION ERROR  (stats/curve.jsonl)")
    if not curve:
        rep.info("no curve: training was not done with tools/train.py (both pipelines use it).")
        rep.info("Without the curve only the final point is visible: overfitting cannot be assessed.")
        return
    steps = [r["step"] for r in curve]
    pt = np.array([r["train"]["psnr"] for r in curve])
    pv = np.array([r["val"]["psnr"] for r in curve])
    gap = pt - pv
    rep.info(f"{'step':>7}  {'PSNR train':>10}  {'PSNR val':>8}  {'diff.':>6}  {'SSIM val':>8}  "
             f"{'LPIPS val':>9}  {'Gaussians':>10}")
    for r, g in zip(curve, gap):
        rep.info(f"{num(r['step']):>7}  {num(r['train']['psnr'], 2):>10}  {num(r['val']['psnr'], 2):>8}  "
                 f"{num(float(g), 2):>6}  {num(r['val']['ssim'], 3):>8}  {num(r['val']['lpips'], 3):>9}  "
                 f"{num(r['num_GS']):>10}")
    nval = curve[-1]["val"].get("images", 0)
    if nval < 5:
        rep.info(f"only {nval} evaluation images (large --test-every): the evaluation curve is unreliable")
    ib = int(np.argmax(pv))
    rep.item("best_psnr_val", "Best evaluation PSNR", float(pv[ib]),
             f"{num(float(pv[ib]), 2)} dB at step {num(steps[ib])}" + ("  (the last)" if ib == len(pv) - 1 else ""))
    drop = float(pv[ib] - pv[-1])
    if ib < len(pv) - 1 and drop > 0.3:
        rep.problem("warning", f"Overfitting: the evaluation PSNR drops by {num(drop, 2)} dB after step "
                    f"{num(steps[ib])}, while the training one keeps rising by {num(float(pt[-1] - pt[ib]), 2)} dB",
                    f"The splat improves on the images it sees and gets worse on the others. Train again with "
                    f"{steps[ib]} steps, or fewer Gaussians (--cap-max) or more images in the worst areas.")
    rep.item("train_val_gap_db", "Training − evaluation difference (end)", float(gap[-1]),
             f"{num(float(gap[-1]), 2)} dB", "train_val_gap_db",
             "The splat 'memorizes' the training images: inaccurate poses, changing exposure or "
             "areas seen by few images.")
    im = int(np.searchsorted(steps, steps[-1] / 2))
    d_gap, d_val = float(gap[-1] - gap[im]), float(pv[-1] - pv[im])
    rep.item("gap_growth_db", "Growth of the difference in the second half", d_gap,
             f"{num(d_gap, 2)} dB  (evaluation PSNR {'+' if d_val >= 0 else ''}{num(d_val, 2)} dB)")
    if d_gap > 1.0 and d_val < 0.3:
        rep.problem("warning", f"The training − evaluation difference grows by {num(d_gap, 2)} dB in the second "
                    f"half and the evaluation does not improve",
                    "Start of overfitting: the extra steps only copy the training images. "
                    "Fewer steps, or more images.")
    ic = int(np.searchsorted(steps, 0.8 * steps[-1]))
    if ic < len(pv) - 1:
        rise = float(pv[-1] - pv[ic])
        rep.item("psnr_val_last_20", "Evaluation PSNR in the last 20% of the steps", rise,
                 f"{'+' if rise >= 0 else ''}{num(rise, 2)} dB")
        if rise > 0.3:
            rep.info("the evaluation still improves: with more steps the splat gets better")
        elif abs(rise) <= 0.3 and drop <= 0.3:
            rep.info("the evaluation is flat: more steps help little")


def analyze_convergence(curves, rep):
    if not curves or "train/loss" not in curves:
        rep.info("TensorBoard curves not available (the gpu environment is needed)")
        return
    l = curves["train/loss"]
    n = len(l)
    if n < 10:
        return
    end, before = l[int(0.9 * n):, 1].mean(), l[int(0.7 * n):int(0.8 * n), 1].mean()
    drop = float((before - end) / before)
    rep.item("final_loss", "Final loss (mean of the last 10%)", float(end), num(float(end), 4))
    rep.item("final_loss_drop", "Loss drop between 70–80% and 90–100% of the steps", drop, pct(drop))
    if drop > 0.03:
        rep.info("the loss is still going down: with more steps the splat will improve")


def analyze_ply(scene, run, cfg, final, depths, rep, dist):
    """dist: dictionary filled with the distributions for splat.png."""
    rep.section("splat", "6. SPLAT  (.ply)")
    p = latest(run / "ply", "point_cloud_{n}.ply")
    if not p:
        rep.info("no .ply in ply/: skipped")
        return
    try:
        from plyfile import PlyData
    except ImportError:
        rep.info("plyfile not available: skipped")
        return
    el = PlyData.read(str(p[1]))["vertex"]
    names = [q.name for q in el.properties]
    if not {"x", "opacity", "scale_0"} <= set(names):
        rep.info(f"{p[1].name}: not a standard 3DGS format (compressed?), skipped")
        return
    xyz = np.stack([el["x"], el["y"], el["z"]], 1).astype(np.float64)
    opa = 1 / (1 + np.exp(-np.asarray(el["opacity"], np.float64)))
    sc = np.exp(np.stack([el["scale_0"], el["scale_1"], el["scale_2"]], 1).astype(np.float64))
    n = len(xyz)
    nrest = sum(q.startswith("f_rest_") for q in names)
    rep.item("file", "File", str(p[1].relative_to(scene)),
             f"{p[1].relative_to(scene)}  ({num(p[1].stat().st_size / 1e6, 1)} MB, SH degree "
             f"{int(round(math.sqrt(nrest / 3 + 1) - 1))})")
    rep.item("count", "Gaussians", n, num(n))
    bad = int((~np.isfinite(xyz).all(1) | ~np.isfinite(sc).all(1) | ~np.isfinite(opa)).sum())
    rep.item("invalid_values", "Gaussians with NaN/infinity", bad, str(bad), "invalid_values",
             "Unstable training: train again (possibly with lower learning rates).")
    transp = float((opa < 0.05).mean())
    mcmc = (cfg.get("strategy") or {}).get("_type") == "MCMCStrategy"
    rep.item("opacity_median", "Opacity (median)", float(np.median(opa)), num(float(np.median(opa)), 3))
    rep.item("transparent_fraction", "Almost transparent Gaussians (opacity < 0.05)", transp, pct(transp),
             None if mcmc else "transparent_fraction",
             "Many useless Gaussians: wasted memory. Normal in the first steps, not at the end of training.")
    if mcmc:
        rep.info("normal with mcmc (opacity-reg pushes opacity down): they weigh on the render, "
                 "they can be removed in SuperSplat or with tools/v2/cleanup.py")
    vis = opa > 0.1
    s_sorted = np.sort(sc, 1)[:, ::-1]
    dist.update(opacity=opa, sigma_max=s_sorted[vis, 0], shape=s_sorted[vis, 0] / np.maximum(s_sorted[vis, 1], 1e-12),
                n=n, n_vis=int(vis.sum()))
    rep.item("visible", "Visible Gaussians (opacity > 0.1)", int(vis.sum()), f"{num(int(vis.sum()))} ({pct(float(vis.mean()))})")
    s = np.sort(sc, 1)[:, ::-1]
    needles = float((s[vis, 0] / np.maximum(s[vis, 1], 1e-12) > 10).mean())
    rep.item("needle_fraction", "Visible needle-like (long axis > 10× middle)", needles, pct(needles), "needle_fraction",
             "Many 'needles': few views from different angles. Visible as streaks when moving off the path.")
    lo, hi = np.percentile(xyz[vis], 1, 0), np.percentile(xyz[vis], 99, 0)
    rep.item("extent", "Extent of the splat (1st–99th perc., X×Y×Z)", (hi - lo).tolist(),
             " × ".join(num(float(v), 2) for v in hi - lo) + "  (meters if the scale was applied)")
    if cfg.get("normalize_world_space") or final is None:
        rep.info("comparison with the cameras skipped (scene normalized by gsplat or model missing)")
        return
    pts = final["xyz"]
    plo, phi = np.percentile(pts, 2, 0), np.percentile(pts, 98, 0)
    diag = float(np.linalg.norm(phi - plo))
    giant = float((s[vis, 0] > 0.05 * diag).mean())
    dist["giant_threshold"] = 0.05 * diag
    rep.item("giant_fraction", "Visible giants (σ > 5% of the scene)", giant, pct(giant, 2), "giant_fraction",
             "Large blurry blobs: areas seen by few images or too far away. More images there.")
    marg = 0.5 * (phi - plo)
    outside = float(((xyz[vis] < plo - marg) | (xyz[vis] > phi + marg)).any(1).mean())
    rep.item("far_fraction", "Visible far from the COLMAP points", outside, pct(outside, 2), "far_fraction",
             "Gaussians outside the room: background (windows) or floaters. Clean up with SuperSplat.")
    if depths:
        from scipy.spatial import cKDTree
        cc = np.array([im["C"] for im in final["imgs"].values()])
        d, _ = cKDTree(cc).query(xyz)
        thr = 0.1 * float(np.median(depths))
        near = float((d[vis] < thr).mean())
        rep.item("near_camera_fraction", "Visible stuck to the cameras", near,
                 f"{pct(near, 2)}  (closer than {num(thr, 3)} units)", "near_camera_fraction",
                 "Floaters in front of the lens: they compensate for inconsistent images (exposure, poses, moving "
                 "objects). Clean up with SuperSplat and fix the cause.")


def render_all(scene, run, cfg, tab, rep):
    """Renders all images (training and evaluation) with the splat, like gsplat does. Needs the GPU."""
    rep.section("render", "5b. GSPLAT: RENDER OF ALL IMAGES  (--gpu)")
    try:
        import torch
        from gsplat import rasterization
        from torchmetrics.functional.image import structural_similarity_index_measure as ssim
        sys.path.insert(0, str(GSPLAT_EXAMPLES))
        from datasets.colmap import Dataset, Parser
    except ImportError as e:
        rep.info(f"not available ({e}): use the gpu environment and download the scripts into third_party/gsplat")
        return
    if not torch.cuda.is_available():
        rep.info("CUDA not available: skipped")
        return
    ck = latest(run / "ckpts", "ckpt_{n}_rank0.pt")
    if not ck:
        rep.info("no checkpoint in ckpts/: skipped")
        return
    dev = "cuda"
    sp = torch.load(ck[1], map_location=dev, weights_only=True)["splats"]
    if "sh0" not in sp:
        rep.info("checkpoint with app_opt: not handled, skipped")
        return
    with contextlib.redirect_stdout(io.StringIO()):
        parser = Parser(str(scene), factor=cfg.get("data_factor") or 1,
                        normalize=bool(cfg.get("normalize_world_space")), test_every=cfg.get("test_every") or 8)
    means, quats = sp["means"], sp["quats"]
    scales, opac = torch.exp(sp["scales"]), torch.sigmoid(sp["opacities"])
    colors = torch.cat([sp["sh0"], sp["shN"]], 1)
    res = {"train": [], "val": []}
    print("Rendering all images with the splat...", file=sys.stderr)
    with torch.no_grad():
        for split in ("train", "val"):
            ds = Dataset(parser, split=split)
            for i in range(len(ds)):
                d = ds[i]
                name = parser.image_names[ds.indices[i]]
                gt = (d["image"].to(dev) / 255.0)[None]
                H, W = gt.shape[1:3]
                img, _, _ = rasterization(
                    means=means, quats=quats, scales=scales, opacities=opac, colors=colors,
                    viewmats=torch.linalg.inv(d["camtoworld"][None].to(dev)), Ks=d["K"][None].to(dev),
                    width=W, height=H, sh_degree=cfg.get("sh_degree", 3),
                    near_plane=cfg.get("near_plane", 0.01), far_plane=cfg.get("far_plane", 1e10),
                    packed=bool(cfg.get("packed")), camera_model=cfg.get("camera_model") or "pinhole",
                    rasterize_mode="antialiased" if cfg.get("antialiased") else "classic",
                    with_ut=bool(cfg.get("with_ut")), with_eval3d=bool(cfg.get("with_eval3d")))
                img = img.clamp(0, 1)
                mse = float(((img - gt) ** 2).mean())
                p = -10 * math.log10(max(mse, 1e-10))
                s = float(ssim(img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0))
                tab[name].update(psnr_render=p, ssim_render=s)
                res[split].append((p, s, name))
    pt = np.mean([x[0] for x in res["train"]]) if res["train"] else None
    pv = np.mean([x[0] for x in res["val"]]) if res["val"] else None
    rep.item("psnr_train", "Mean PSNR on the training images", pt, f"{num(pt, 2)} dB")
    rep.item("psnr_val", "Mean PSNR on the evaluation images", pv, f"{num(pv, 2)} dB")
    if pt is not None and pv is not None:
        rep.item("train_val_gap_db", "Training − evaluation difference", float(pt - pv), f"{num(float(pt - pv), 2)} dB",
                 "train_val_gap_db",
                 "The splat 'memorizes' the training images: inaccurate poses or areas seen by few images.")
    everything = sorted(res["train"] + res["val"])
    rep.info("worst rendered images: " + ", ".join(f"{n} {num(p, 1)} dB" for p, _, n in everything[:6]))


# ---------------------------------------------------------------------------
# Times, correlations, plots
# ---------------------------------------------------------------------------
def analyze_times(scene, rep):
    rep.section("times", "7. TIMES  (log_*.txt)")
    found = False
    for p in sorted(scene.glob("log_*.txt")):
        t = re.findall(r"Elapsed time: ([\d.]+) \[minutes\]", read_log(p))
        if t:
            found = True
            rep.item(p.stem, p.stem.replace("log_", ""), float(t[-1]), f"{num(float(t[-1]), 2)} min")
    if not found:
        rep.info("no time found in the logs")


def correlations(names, tab, rep):
    """With enough images with PSNR: what does a low PSNR depend on?"""
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return
    col = "psnr_render" if any("psnr_render" in tab[n] for n in names) else "psnr_val"
    rows = [tab[n] for n in names if col in tab[n]]
    if len(rows) < 15:
        return
    rep.info(f"correlation (Spearman) between {col} and other measures, over {len(rows)} images:")
    for c in ("sharpness", "keypoints", "neighbors", "observations_3d", "reprojection_error_px", "brightness"):
        xy = [(r[c], r[col]) for r in rows if r.get(c) is not None]
        if len(xy) >= 15:
            rho = spearmanr(*zip(*xy))[0]
            if np.isfinite(rho):
                rep.info(f"  {c:<24} ρ = {num(float(rho), 2):>6}" + ("  ←" if abs(rho) >= 0.4 else ""))


CHROME = {"text": "#191919", "text2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
          "series1": "#257de0", "series2": "#f47230", "severe": "#dc3c3d", "warning": "#fbb315"}


def _style(ax):
    ax.grid(axis="y", color=CHROME["grid"], lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(CHROME["axis"])
    ax.tick_params(colors=CHROME["text2"], labelsize=8)


def plot_per_image(names, tab, out, heading):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    panels = [("sharpness", "Sharpness"), ("brightness", "Brightness"), ("keypoints", "SIFT features"),
              ("neighbors", "Connected images"), ("observations_3d", "3D points seen"),
              ("reprojection_error_px", "Reproj. error (px)")]
    panels = [p for p in panels if any(tab[n].get(p[0]) is not None for n in names)]
    psnr = any("psnr_render" in tab[n] or "psnr_val" in tab[n] for n in names)
    if psnr:
        panels.append(("psnr", "PSNR (dB)"))
    if not panels:
        return False
    x = np.arange(len(names))
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 1.7 * len(panels) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    reg = "registered" in tab[names[0]] or any("registered" in tab[n] for n in names)
    discarded = {n for n in names if reg and not tab[n].get("registered")}
    other = {n for n in discarded if "raw_model" in tab[n]}
    for ax, (col, label) in zip(axes, panels):
        _style(ax)
        for g in runs_of(names, discarded - other):
            ax.axvspan(g[0] - 0.5, g[-1] + 0.5, color=CHROME["severe"], alpha=0.13, lw=0)
        for g in runs_of(names, other):
            ax.axvspan(g[0] - 0.5, g[-1] + 0.5, color=CHROME["warning"], alpha=0.25, lw=0)
        ax.set_ylabel(label, color=CHROME["text2"], fontsize=9)
        if col == "psnr":
            for k, c, lab in (("train", CHROME["series1"], "training"), ("val", CHROME["series2"], "evaluation")):
                pts = [(i, tab[n].get("psnr_render", tab[n].get("psnr_val"))) for i, n in enumerate(names)
                       if tab[n].get("split") == k and ("psnr_render" in tab[n] or "psnr_val" in tab[n])]
                if pts:
                    ax.plot(*zip(*pts), "o", ms=3.5, color=c, label=lab)
            ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=CHROME["text2"])
            continue
        y = np.array([tab[n].get(col, np.nan) if tab[n].get(col) is not None else np.nan for n in names], float)
        ax.plot(x, y, color=CHROME["series1"], lw=1.4)
        if col == "sharpness":
            bl = [i for i, n in enumerate(names) if tab[n].get("blurry")]
            ax.plot(bl, y[bl], "o", ms=4, color=CHROME["severe"], mec="white", mew=0.8)
    step = max(1, len(names) // 25)
    axes[-1].set_xticks(x[::step])
    axes[-1].set_xticklabels([names[i] for i in x[::step]], rotation=60, ha="right", fontsize=7)
    axes[-1].set_xlim(-0.5, len(names) - 0.5)
    leg = []
    if discarded - other:
        leg.append(Patch(color=CHROME["severe"], alpha=0.3, label="discarded by COLMAP"))
    if other:
        leg.append(Patch(color=CHROME["warning"], alpha=0.5, label="in another COLMAP model"))
    if any(tab[n].get("blurry") for n in names):
        leg.append(Line2D([], [], marker="o", ls="", color=CHROME["severe"], label="blurry image (vs. its neighbors)"))
    if leg:
        fig.legend(handles=leg, loc="upper right", ncol=3, fontsize=8, frameon=False, labelcolor=CHROME["text2"])
    fig.suptitle(heading, x=0.01, ha="left", color=CHROME["text"], fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


def _smooth(s, v, k):
    """Moving average over k points (k >= 1), with the steps aligned to the end of the window."""
    k = max(1, min(k, len(v)))
    return s[k - 1:], np.convolve(v, np.ones(k) / k, "valid")


def plot_training(curves, curve, cfg, out, heading):
    """2×4 panels: loss, PSNR train/val, difference, Gaussians; SSIM, LPIPS, memory, speed."""
    tb = bool(curves) and "train/loss" in curves
    if not tb and not curve:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TR, VA, GR = CHROME["series1"], CHROME["series2"], CHROME["text2"]
    fig, axes = plt.subplots(2, 4, figsize=(19, 7.8))
    ax = axes.ravel()
    for a in ax:
        _style(a)
        a.set_xlabel("step", fontsize=8, color=GR)

    def head(a, t):
        a.set_title(t, loc="left", fontsize=10, color=CHROME["text"])

    def empty(a, text):
        a.text(0.5, 0.5, text, ha="center", va="center", fontsize=8.5, color=GR, transform=a.transAxes)
        a.set_xticks([])
        a.set_yticks([])

    no_curve = "needs training with tools/train.py\n(both pipelines use it)"
    leg = dict(fontsize=8, frameon=False, labelcolor=GR)

    # 1. training loss (per step, on the current batch)
    head(ax[0], "Training loss (lower = better)")
    if tb:
        s, v = curves["train/loss"][:, 0], curves["train/loss"][:, 1]
        k = max(3, len(v) // 20)
        ax[0].plot(s, v, color=TR, lw=0.8, alpha=0.25)
        ax[0].plot(*_smooth(s, v, k), color=TR, lw=1.6, label="total")
        for tag, lab, ls in (("train/l1loss", "L1: mean error per pixel", "--"), ("train/ssimloss", "1 − SSIM", ":")):
            if tag in curves:
                ax[0].plot(*_smooth(curves[tag][:, 0], curves[tag][:, 1], k), color=GR, lw=1.2, ls=ls, label=lab)
        ax[0].legend(loc="upper right", **leg)
    else:
        empty(ax[0], "no TensorBoard data (tb/)")

    # 2-3, 5-6. training and evaluation error, measured during training
    if curve:
        x = np.array([r["step"] for r in curve])
        m = {sp: {k: np.array([r[sp][k] for r in curve]) for k in ("psnr", "ssim", "lpips")} for sp in ("train", "val")}
        ib = int(np.argmax(m["val"]["psnr"]))
        for a, k, t in ((ax[1], "psnr", "PSNR in dB (higher = better)"), (ax[4], "ssim", "SSIM (higher = better)"),
                        (ax[5], "lpips", "LPIPS (lower = better)")):
            head(a, t)
            a.plot(x, m["train"][k], "o-", ms=3, lw=1.5, color=TR, label="training images")
            a.plot(x, m["val"][k], "o-", ms=3, lw=1.5, color=VA, label="evaluation images")
            a.axvline(x[ib], color=GR, lw=0.8, ls="--")
        last = ib == len(x) - 1
        ax[1].text(x[ib], ax[1].get_ylim()[0], (" best evaluation " if last else " best\n evaluation"),
                   fontsize=7.5, color=GR, va="bottom", ha="right" if last else "left")
        ax[1].legend(loc="center right", **leg)
        gap = m["train"]["psnr"] - m["val"]["psnr"]
        head(ax[2], "Training − evaluation difference (dB)")
        ax[2].axhline(0, color=CHROME["axis"], lw=0.8)
        ax[2].axhline(THRESHOLDS["train_val_gap_db"][0], color=CHROME["warning"], lw=1, ls="--",
                      label=f"⚠ threshold ({num(THRESHOLDS['train_val_gap_db'][0])} dB)")
        ax[2].fill_between(x, 0, gap, color=CHROME["text"], alpha=0.07, lw=0)
        ax[2].plot(x, gap, "o-", ms=3, lw=1.5, color=CHROME["text"], label="difference")
        ax[2].set_ylim(min(-0.5, float(gap.min()) - 0.2), max(THRESHOLDS["train_val_gap_db"][0] + 0.5, float(gap.max()) + 0.3))
        ax[2].legend(loc="lower right", **leg)
    else:
        for a, t in ((ax[1], "PSNR in dB"), (ax[2], "Training − evaluation difference"), (ax[4], "SSIM"),
                     (ax[5], "LPIPS")):
            head(a, t)
            empty(a, no_curve)

    # 4. Gaussians
    head(ax[3], "Gaussians")
    if tb and "train/num_GS" in curves:
        from matplotlib.ticker import FuncFormatter
        ax[3].plot(curves["train/num_GS"][:, 0], curves["train/num_GS"][:, 1], color=TR, lw=1.6)
        ax[3].yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v)))
        cap = (cfg.get("strategy") or {}).get("cap_max")
        if cap:
            ax[3].axhline(cap, color=GR, lw=0.8, ls="--", label=f"cap-max limit ({num(cap)})")
            ax[3].legend(loc="center left", **leg)
    else:
        empty(ax[3], "no data")

    # 7. memory
    head(ax[6], "GPU memory (GB)")
    if tb and "train/mem" in curves:
        ax[6].plot(curves["train/mem"][:, 0], curves["train/mem"][:, 1], color=TR, lw=1.6)
    else:
        empty(ax[6], "no data")

    # 8. speed, without the intervals that contain an evaluation
    head(ax[7], "Speed (steps per second)")
    if tb and curves["train/loss"].shape[1] > 2 and len(curves["train/loss"]) > 3:
        s, w = curves["train/loss"][:, 0], curves["train/loss"][:, 2]
        speed = np.diff(s) / np.maximum(np.diff(w), 1e-6)
        ok = np.ones(len(speed), bool)
        ok[0] = False  # the first interval contains the startup
        if curve:
            j = np.searchsorted(s, [r["step"] - 1 for r in curve]) - 1
            ok[j[(j >= 0) & (j < len(ok))]] = False
        ax[7].plot(s[1:][ok], speed[ok], color=TR, lw=1.4)
        ax[7].set_ylim(bottom=0)
    else:
        empty(ax[7], "no data")

    fig.suptitle(heading, x=0.01, ha="left", color=CHROME["text"], fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


def plot_splat(dist, out, heading):
    """Histograms of the final Gaussians: opacity (all), size and shape (visible)."""
    if not dist or "opacity" not in dist:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GR = CHROME["text2"]
    leg = dict(fontsize=8, frameon=False, labelcolor=GR)
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
    for a in ax:
        _style(a)
        a.set_ylabel("Gaussians", fontsize=8, color=GR)

    opa = dist["opacity"]
    ax[0].hist(opa, bins=np.linspace(0, 1, 51), color=CHROME["series1"])
    ax[0].set_yscale("log")
    ax[0].axvline(0.05, color=CHROME["severe"], lw=1, ls="--", label=f"< 0.05 almost transparent: {pct(float((opa < 0.05).mean()))}")
    ax[0].axvline(0.1, color=GR, lw=1, ls=":", label=f"> 0.1 visible: {pct(float((opa > 0.1).mean()))}")
    ax[0].set_title(f"Opacity (all {num(dist['n'])} Gaussians)", loc="left", fontsize=10, color=CHROME["text"])
    ax[0].set_xlabel("opacity (0 = invisible, 1 = full)", fontsize=8, color=GR)
    ax[0].legend(loc="upper center", **leg)

    sm = dist["sigma_max"]
    sm = sm[sm > 0]
    if len(sm):
        ax[1].hist(sm, bins=np.logspace(np.log10(sm.min()), np.log10(sm.max()), 60), color=CHROME["series1"])
        ax[1].set_xscale("log")
        sg = dist.get("giant_threshold")
        if sg:
            ax[1].axvline(sg, color=CHROME["severe"], lw=1, ls="--",
                          label=f"giants (> 5% of the scene): {pct(float((sm > sg).mean()), 2)}")
            ax[1].legend(loc="upper left", **leg)
    ax[1].set_title(f"Size: longest axis (the {num(dist['n_vis'])} visible)", loc="left", fontsize=10,
                    color=CHROME["text"])
    ax[1].set_xlabel("σ in scene units (meters if scaled)", fontsize=8, color=GR)

    fo = dist["shape"]
    fo = fo[np.isfinite(fo) & (fo >= 1)]
    if len(fo):
        ax[2].hist(fo, bins=np.logspace(0, np.log10(max(fo.max(), 11)), 60), color=CHROME["series1"])
        ax[2].set_xscale("log")
        ax[2].axvline(10, color=CHROME["severe"], lw=1, ls="--", label=f"needles (> 10×): {pct(float((fo > 10).mean()))}")
        ax[2].legend(loc="upper right", **leg)
    ax[2].set_title("Shape: long axis / middle axis (visible)", loc="left", fontsize=10, color=CHROME["text"])
    ax[2].set_xlabel("1 = round, 10 = needle", fontsize=8, color=GR)

    fig.suptitle(heading, x=0.01, ha="left", color=CHROME["text"], fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path, help="scene folder, e.g. data/room")
    ap.add_argument("--results", type=Path, help="gsplat results folder (default: the most recent)")
    ap.add_argument("--model", type=Path, help="COLMAP model used by gsplat (default: SCENE/sparse/0)")
    ap.add_argument("--gpu", action="store_true", help="renders all images with the splat: PSNR and SSIM image by image")
    ap.add_argument("--output", type=Path, help="where to write the files (default: SCENE/diagnostics)")
    a = ap.parse_args()
    scene = a.scene.resolve()
    if not scene.is_dir():
        sys.exit(f"{a.scene}: folder not found")

    rep = Report()
    tab = defaultdict(dict)
    img_dir = scene / "images"
    folder_names = sorted((p.relative_to(img_dir).as_posix() for p in img_dir.rglob("*")
                           if p.suffix.lower() in EXTENSIONS), key=natural_key) if img_dir.is_dir() else []

    # COLMAP models
    raw_dir = scene / "sparse_raw" if (scene / "sparse_raw").is_dir() else scene / "sparse"
    raw = [(d, read_model(d)) for d in find_models(raw_dir)]
    if a.model:
        final_dir = a.model.resolve()
    elif (scene / "sparse" / "0" / "images.bin").exists():
        final_dir = scene / "sparse" / "0"
    elif (scene / "sparse" / "images.bin").exists():
        final_dir = scene / "sparse"
    else:
        final_dir = None
    final = next((m for d, m in raw if d == final_dir), None) or (read_model(final_dir) if final_dir else None)
    provisional = False
    if final is None and raw:  # right after the mapper, before the upright/scale steps: look at the largest model
        final_dir, final = max(raw, key=lambda x: len(x[1]["imgs"]))
        provisional = True

    names = folder_names or sorted({im["name"] for _, m in raw for im in m["imgs"].values()}, key=natural_key)
    for n in names:
        tab[n]  # creates the row

    rep.lines.append(f"RECONSTRUCTION DIAGNOSTICS: {a.scene}")
    analyze_images(img_dir, folder_names, tab, rep)
    if (scene / "database.db").exists():
        analyze_database(scene / "database.db", folder_names, tab, rep)
    else:
        rep.section("colmap_features", "2. COLMAP: FEATURES AND MATCHING  (database.db)")
        rep.info("database.db missing: skipped")
    analyze_mapper(scene, raw, final, names, tab, rep, provisional)
    depths = []
    if final is not None:
        depths = analyze_model(scene, final_dir, final, names, tab, rep, provisional)

    runs = find_results(scene)
    run = a.results.resolve() if a.results else (runs[-1] if runs else None)
    curves, curve, cfg, dist = None, None, {}, {}
    if run is not None:
        cfg, _ = analyze_gsplat(scene, run, final, tab, rep, runs)
        curves = tensorboard_curves(run)
        analyze_convergence(curves, rep)
        if a.gpu:
            render_all(scene, run, cfg, tab, rep)
        correlations(names, tab, rep)
        curve = read_curve(run)
        analyze_curve(curve, rep)
        analyze_ply(scene, run, cfg, final, depths, rep, dist)
    else:
        rep.section("gsplat", "5. GSPLAT")
        rep.info("no results folder (with cfg.yml): skipped")
    analyze_times(scene, rep)

    # summary of the problems, in pipeline order
    rep.lines += ["", "PROBLEMS FOUND  (solve from the top: the first ones often cause the later ones)", "═" * 80]
    if not rep.problems:
        rep.lines.append("  none above the thresholds")
    for level, stage, descr, advice in rep.problems:
        rep.lines.append(f"  {SYMBOLS[level]} [{stage}] {descr}")
        rep.lines.append(f"      → {advice}")

    out = (a.output or scene / "diagnostics").resolve()
    out.mkdir(parents=True, exist_ok=True)
    heading = f"{scene.name}" + (f" · {run.name}" if run else "")
    written = ["report.txt", "report.json", "per_image.csv"]
    if plot_per_image(names, tab, out / "per_image.png", f"Image-by-image diagnostics: {heading}"):
        written.append("per_image.png")
    if plot_training(curves, curve, cfg, out / "training.png", f"gsplat training: {heading}"):
        written.append("training.png")
    if plot_splat(dist, out / "splat.png", f"Final Gaussians: {heading}"):
        written.append("splat.png")
    rep.lines += ["", f"Files written in {out}: {', '.join(written)}"]

    text = "\n".join(rep.lines)
    print(text)
    (out / "report.txt").write_text(text + "\n")
    data = dict(rep.data, problems=[{"level": l, "stage": s, "problem": d, "advice": c}
                                    for l, s, d, c in rep.problems])
    (out / "report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                                default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    columns = ["name", "registered", "raw_model", "split", "width", "height", "sharpness", "sharpness_rel_neighbors",
               "low_detail", "blurry", "brightness", "saturated_pct", "black_pct", "contrast", "noise_sigma", "snr_db",
               "diff_from_prev", "keypoints", "neighbors", "inliers_total", "no_parallax_pairs_pct", "observations_3d",
               "reprojection_error_px", "median_depth", "step_from_prev", "rotation_from_prev_deg", "psnr_val",
               "psnr_render", "ssim_render"]
    with open(out / "per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for n in names:
            r = tab[n]
            w.writerow([n] + [round(r[c], 4) if isinstance(r.get(c), float) else r.get(c, "") for c in columns[1:]])


if __name__ == "__main__":
    main()
