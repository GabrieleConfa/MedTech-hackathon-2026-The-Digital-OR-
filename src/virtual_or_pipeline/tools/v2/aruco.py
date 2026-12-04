"""Scale in meters and reference frame from ArUco markers (4×4 dictionary).

After COLMAP every image has its pose. The four corners of each marker are seen in
many images: they are triangulated in 3D and compared with the true side (e.g. 15 cm).
From there:
  - scale: true side / reconstructed side (median over all sides of all markers);
  - floor: plane through the corners of the lowest horizontal markers -> Y = 0;
  - origin: center of marker --origin (default 0) if it lies on the floor;
  - X and Z axes: the previous ones (aligned to the walls by COLMAP), only levelled on
    the floor, so the walls stay parallel to the axes.

Writes into SCENE/: aruco.json (transform and position of every marker in meters) and
aruco.txt (report: measured side of every marker, height of the markers above the floor,
distances between markers to check with a tape measure).

    python tools/v2/aruco.py data/room --side 15            # measurement only, changes nothing
The v2 pipeline uses it with --aruco 15 and applies the transform to the COLMAP model.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np

DICTIONARY = cv2.aruco.DICT_4X4_50
MAX_ERROR_PX = 2.0
MIN_VIEWS = 3


def load(model):
    from pycolmap import SceneManager
    with contextlib.redirect_stdout(io.StringIO()):
        sm = SceneManager(str(model))
        sm.load_cameras()
        sm.load_images()
    return sm


def camera_params(cam):
    K = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], float)
    d = np.array([getattr(cam, k, 0.0) for k in ("k1", "k2", "p1", "p2")], float)
    return K, d


def detect(folder, sm):
    """{(id, corner): [(P 3×4, normalized xy)]} and number of images per marker."""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), p)
    obs, images = {}, {}
    for im in sm.images.values():
        g = cv2.imread(str(folder / im.name), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        corners, ids, _ = det.detectMarkers(g)
        if ids is None:
            continue
        K, d = camera_params(sm.cameras[im.camera_id])
        P = np.hstack([im.R(), np.asarray(im.tvec).reshape(3, 1)])
        for k, c in zip(ids.ravel(), corners):
            n = cv2.undistortPoints(c.reshape(-1, 1, 2).astype(np.float64), K, d).reshape(4, 2)
            images[int(k)] = images.get(int(k), 0) + 1
            for j in range(4):
                obs.setdefault((int(k), j), []).append((P, n[j], K[0, 0]))
    return obs, images


def triangulate(views):
    """DLT on all views, then drop the views with error > MAX_ERROR_PX and repeat."""
    use = list(range(len(views)))
    X, err = None, None
    for _ in range(3):
        if len(use) < MIN_VIEWS:
            return None, None, len(use)
        A = []
        for i in use:
            P, (x, y), _ = views[i]
            A += [x * P[2] - P[0], y * P[2] - P[1]]
        _, _, Vt = np.linalg.svd(np.array(A))
        X = Vt[-1][:3] / Vt[-1][3]
        err = []
        for P, (x, y), f in views:
            q = P @ np.append(X, 1)
            err.append(f * np.hypot(q[0] / q[2] - x, q[1] / q[2] - y) if q[2] > 0 else 1e9)
        err = np.array(err)
        new = [i for i in range(len(views)) if err[i] < MAX_ERROR_PX]
        if new == use:
            break
        use = new
    if len(use) < MIN_VIEWS:
        return None, None, len(use)
    return X, float(np.median(err[use])), len(use)


def rotation_between(a, b):
    """Smallest rotation that takes unit vector a onto unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def compute(scene, side_m, origin=0):
    scene = Path(scene)
    sm = load(scene / "sparse/0")
    folder = scene / "images_raw" if (scene / "images_raw").is_dir() else scene / "images"
    obs, images = detect(folder, sm)
    markers = {}
    for k in sorted({k for k, _ in obs}):
        corners, errs, views = [], [], []
        for j in range(4):
            X, e, n = triangulate(obs.get((k, j), []))
            if X is None:
                break
            corners.append(X), errs.append(e), views.append(n)
        if len(corners) < 4:
            continue
        C = np.array(corners)
        sides = np.linalg.norm(C - np.roll(C, -1, 0), axis=1)
        if sides.max() / sides.min() > 1.15:  # not a square: false positive or bad triangulation
            continue
        nrm = np.cross(C[1] - C[0], C[3] - C[0])
        markers[k] = {"corners": C, "sides": sides, "normal": nrm / np.linalg.norm(nrm),
                      "error_px": float(np.mean(errs)), "views": int(min(views)), "images": images[k]}
    if not markers:
        raise RuntimeError("no ArUco marker triangulated: 4×4 markers seen in at least 3 images are needed")

    # scale
    all_sides = np.concatenate([m["sides"] for m in markers.values()])
    s = side_m / float(np.median(all_sides))
    for m in markers.values():
        m["side_cm"] = 100 * s * float(np.mean(m["sides"]))

    # floor: the lowest horizontal markers (with respect to the Y axis of the upright COLMAP model)
    C_cam = np.array([im.C() for im in sm.images.values()])
    up = np.array([0.0, 1.0, 0.0])
    horiz = {k: m for k, m in markers.items() if abs(np.dot(m["normal"], up)) > np.cos(np.radians(25))}
    floor = []
    if horiz:
        y = {k: float(m["corners"][:, 1].mean()) for k, m in horiz.items()}
        ymin = min(y.values())
        floor = sorted(k for k in horiz if (y[k] - ymin) * s < 0.30)
    if floor:
        P = np.concatenate([markers[k]["corners"] for k in floor])
        cen = P.mean(0)
        n = np.linalg.svd(P - cen)[2][-1]
        if np.dot(C_cam.mean(0) - cen, n) < 0:  # the normal points towards the cameras (up)
            n = -n
        R = rotation_between(n, up)
        k0 = origin if origin in floor else floor[0]
        c0 = markers[k0]["corners"].mean(0)
        o = c0 - np.dot(c0 - cen, n) * n  # marker center, projected onto the plane
    else:
        R, k0 = np.eye(3), None
        o = np.zeros(3)
    t = -s * R @ o
    T = lambda X: s * (np.asarray(X) @ R.T) + t

    result = {"side_m": side_m, "scale": s, "R": R.tolist(), "t": t.tolist(), "origin_marker": k0,
              "floor": floor, "side_spread_pct": float(100 * np.std(all_sides) / np.mean(all_sides)),
              "markers": {}}
    for k, m in markers.items():
        Cn = T(m["corners"])
        result["markers"][str(k)] = {
            "center_m": Cn.mean(0).round(4).tolist(), "corners_m": Cn.round(4).tolist(),
            "side_cm": round(m["side_cm"], 2), "height_cm": round(100 * float(Cn[:, 1].mean()), 1),
            "floor": k in floor, "images": m["images"], "min_views": m["views"],
            "error_px": round(m["error_px"], 2)}
    return result


def report(r):
    lines = [f"ArUco markers 4×4, true side {100 * r['side_m']:.1f} cm",
             f"scale {r['scale']:.5f} (meters per COLMAP unit), spread of the reconstructed sides {r['side_spread_pct']:.1f}%",
             f"floor from markers {r['floor'] or 'none (scale only, axes unchanged)'}; "
             f"origin at the center of marker {r['origin_marker']}", "",
             " id  measured side  height     floor  images views  error    center (x, y, z) m"]
    for k, m in sorted(r["markers"].items(), key=lambda x: int(x[0])):
        c = m["center_m"]
        lines.append(f"{int(k):3d}  {m['side_cm']:9.1f} cm {m['height_cm']:7.1f} cm  {'yes' if m['floor'] else 'no':^9}"
                     f" {m['images']:5d} {m['min_views']:6d} {m['error_px']:5.2f} px  ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f})")
    ks = sorted(r["markers"], key=int)
    if len(ks) > 1:
        lines += ["", "Distances between marker centers (m), to check with a tape measure:"]
        lines.append("      " + "".join(f"{int(k):>8d}" for k in ks))
        for a in ks:
            ca = np.array(r["markers"][a]["center_m"])
            lines.append(f"{int(a):5d} " + "".join(
                f"{np.linalg.norm(ca - np.array(r['markers'][b]['center_m'])):8.3f}" for b in ks))
    return "\n".join(lines)


def quaternion(R):
    """Rotation matrix -> (qw, qx, qy, qz)."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(np.asarray(R)).as_quat()
    return w, x, y, z


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--side", type=float, required=True, help="side of the black square, in cm")
    ap.add_argument("--origin", type=int, default=0, help="id of the floor marker to use as origin")
    a = ap.parse_args()
    print(report(compute(a.scene, a.side / 100, a.origin)))
