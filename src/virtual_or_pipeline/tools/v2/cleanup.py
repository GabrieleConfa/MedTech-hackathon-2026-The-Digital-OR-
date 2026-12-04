"""v2 splat cleanup: removes haze and floaters, and renders a 360° turn away from the camera path.

Criteria (each one is switched off by setting its parameter to 0; the room box with a negative margin):
  opacity       opacity below --min-opacity: almost transparent haze
  contribution  in the render of every image it weighs less than --min-contribution pixels: useless
  bbox          outside the room (depth of all images, or COLMAP points) + --bbox-margin
  empty         it sits in front of the surface (Depth Anything depth) by more than
                --empty-margin in the fraction --empty-fraction of the images that see it:
                a floater in empty space. Small opaque Gaussians are protected (thin
                objects that the estimated depth does not see).

Used in two ways:
  - inside training (tools/v2/train_v2.py, at --cleanup-at of the run), followed by more
    training steps;
  - on its own on a .ply, to try different thresholds without training again:

    pixi run -e gpu --frozen python tools/v2/cleanup.py data/room data/room/results/ply/point_cloud_19999.ply \\
        --min-opacity 0.05 [--output clean.ply]

The 360° turn (turn360_*.jpg): 3 rows × 8 directions from the camera position closest to the
center of the camera path, looking down, straight and up. That is where the clouds show up,
which the evaluation images do not reveal.
"""
import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass
class Thresholds:
    min_opacity: float = 0.005
    min_contribution: float = 0.0
    empty_margin: float = 0.15
    empty_fraction: float = 0.6
    bbox_margin: float = 0.05
    protect: float = 0.01  # max σ below this fraction of the scene and opacity > 0.5: never "empty"


# ---------------------------------------------------------------------------
# Cameras: from the pixels of the image undistorted by gsplat to those of the original image
# ---------------------------------------------------------------------------
@dataclass
class View:
    name: str
    c2w: np.ndarray  # 4×4
    K: np.ndarray    # 3×3, undistorted image
    W: int
    H: int
    camera_id: int


def views_from_parser(parser, indices):
    out = []
    for i in indices:
        cid = parser.camera_ids[i]
        W, H = parser.imsize_dict[cid]
        out.append(View(parser.image_names[i], parser.camtoworlds[i], parser.Ks_dict[cid], W, H, cid))
    return out


def original_size(parser, cid):
    if cid in parser.mapx_dict:
        h, w = parser.mapx_dict[cid].shape
        return w, h
    return parser.imsize_dict[cid]


def original_pixels(parser, cid, u, v):
    """numpy: pixel (u, v) of the image seen by gsplat -> pixel of the original image."""
    if cid not in parser.mapx_dict:
        return u, v
    mx, my = parser.mapx_dict[cid], parser.mapy_dict[cid]
    x0, y0 = parser.roi_undist_dict[cid][:2]
    ui = np.clip(np.round(u).astype(int) + x0, 0, mx.shape[1] - 1)
    vi = np.clip(np.round(v).astype(int) + y0, 0, mx.shape[0] - 1)
    return mx[vi, ui], my[vi, ui]


class GpuPixelMap:
    """Same as original_pixels, on the GPU."""

    def __init__(self, parser, dev):
        self.m = {}
        for cid in parser.mapx_dict:
            self.m[cid] = (torch.from_numpy(parser.mapx_dict[cid]).to(dev),
                           torch.from_numpy(parser.mapy_dict[cid]).to(dev),
                           parser.roi_undist_dict[cid][:2])

    def __call__(self, cid, u, v):
        if cid not in self.m:
            return u, v
        mx, my, (x0, y0) = self.m[cid]
        ui = (u.round().long() + x0).clamp(0, mx.shape[1] - 1)
        vi = (v.round().long() + y0).clamp(0, mx.shape[0] - 1)
        return mx[vi, ui], my[vi, ui]


def load_depth(folder, name):
    if folder is None:
        return None
    f = Path(folder) / (Path(name).stem + ".npy")
    return np.load(f).astype(np.float32) if f.is_file() else None


def diagonal(points):
    lo, hi = np.percentile(points, 2, 0), np.percentile(points, 98, 0)
    return float(np.linalg.norm(hi - lo))


# ---------------------------------------------------------------------------
# Criteria
# ---------------------------------------------------------------------------
def max_contribution(means, quats, scales, opac, views, dev):
    """For each Gaussian, the maximum over all views of the sum of its weights over the pixels."""
    from gsplat import rasterization
    N = len(means)
    cmax = torch.zeros(N, device=dev)
    for vs in views:
        col = torch.ones(N, 3, device=dev, requires_grad=True)
        with torch.enable_grad():
            img, _, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opac, colors=col,
                viewmats=torch.linalg.inv(torch.as_tensor(vs.c2w, dtype=torch.float32, device=dev))[None],
                Ks=torch.as_tensor(vs.K, dtype=torch.float32, device=dev)[None],
                width=vs.W, height=vs.H, sh_degree=None, packed=False)
            img[..., 0].sum().backward()
        cmax = torch.maximum(cmax, col.grad[:, 0])
    return cmax


@torch.no_grad()
def in_empty_space(means, views, parser, depth_dir, margin, dev):
    """How many views see the Gaussian (with valid depth) and in how many it sits in front of the surface."""
    N = len(means)
    n_seen = torch.zeros(N, device=dev)
    n_front = torch.zeros(N, device=dev)
    pixel_map = GpuPixelMap(parser, dev)
    used = 0
    for vs in views:
        D = load_depth(depth_dir, vs.name)
        if D is None:
            continue
        used += 1
        D = torch.from_numpy(D).to(dev)
        Wr, Hr = original_size(parser, vs.camera_id)
        w2c = torch.linalg.inv(torch.as_tensor(vs.c2w, dtype=torch.float32, device=dev))
        Xc = means @ w2c[:3, :3].T + w2c[:3, 3]
        z = Xc[:, 2]
        K = vs.K
        zs = z.clamp(min=1e-6)
        u = K[0, 0] * Xc[:, 0] / zs + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
        inside = (z > 1e-3) & (u >= 0) & (u < vs.W) & (v >= 0) & (v < vs.H)
        idx = torch.nonzero(inside)[:, 0]
        xr, yr = pixel_map(vs.camera_id, u[idx], v[idx])
        xd = (xr * D.shape[1] / Wr).long().clamp(0, D.shape[1] - 1)
        yd = (yr * D.shape[0] / Hr).long().clamp(0, D.shape[0] - 1)
        d = D[yd, xd]
        ok = d > 0
        idx, d = idx[ok], d[ok]
        n_seen[idx] += 1
        n_front[idx] += (z[idx] < (1 - margin) * d).float()
    return n_seen, n_front, used


def room_box(views, parser, depth_dir, colmap_points, margin, samples=2000):
    """Bounding box of the room: depth of all images (white walls and ceiling included)."""
    rng = np.random.default_rng(0)
    pts = []
    for vs in views:
        D = load_depth(depth_dir, vs.name)
        if D is None:
            continue
        Wr, Hr = original_size(parser, vs.camera_id)
        u = rng.uniform(0, vs.W - 1, samples)
        v = rng.uniform(0, vs.H - 1, samples)
        xr, yr = original_pixels(parser, vs.camera_id, u, v)
        d = D[np.clip((yr * D.shape[0] / Hr).astype(int), 0, D.shape[0] - 1),
              np.clip((xr * D.shape[1] / Wr).astype(int), 0, D.shape[1] - 1)]
        ok = d > 0
        K = vs.K
        Xc = np.stack([(u[ok] - K[0, 2]) / K[0, 0] * d[ok], (v[ok] - K[1, 2]) / K[1, 1] * d[ok], d[ok]], 1)
        pts.append(Xc @ vs.c2w[:3, :3].T + vs.c2w[:3, 3])
    if pts:
        P, q, m, source = np.concatenate(pts), 0.5, margin, "depth"
    else:
        P, q, m, source = colmap_points, 1.0, max(margin, 0.15), "COLMAP points"
    lo, hi = np.percentile(P, q, 0), np.percentile(P, 100 - q, 0)
    ext = hi - lo
    return lo - m * ext, hi + m * ext, source


def criteria(means, quats, scales, opac, views, parser, depth_dir, colmap_points, s: Thresholds, dev):
    """Mask of the Gaussians to remove and counts per criterion."""
    N = len(means)
    diag = diagonal(colmap_points)
    masks, info = {}, {}
    if s.min_opacity > 0:
        masks["opacity"] = opac < s.min_opacity
    if s.bbox_margin >= 0:
        lo, hi, source = room_box(views, parser, depth_dir, colmap_points, s.bbox_margin)
        lo_t, hi_t = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (lo, hi))
        masks["bbox"] = ((means < lo_t) | (means > hi_t)).any(1)
        info["bbox"] = {"from": source, "min": lo.round(3).tolist(), "max": hi.round(3).tolist()}
    if s.min_contribution > 0:
        masks["contribution"] = max_contribution(means, quats, scales, opac, views, dev) < s.min_contribution
    if s.empty_fraction > 0 and depth_dir is not None:
        n_seen, n_front, used = in_empty_space(means, views, parser, depth_dir, s.empty_margin, dev)
        protected = (opac > 0.5) & (scales.max(1).values < s.protect * diag)
        masks["empty"] = (n_seen >= 3) & (n_front >= s.empty_fraction * n_seen) & ~protected
        info["empty"] = {"views_with_depth": used}
    remove = torch.zeros(N, dtype=torch.bool, device=dev)
    for m in masks.values():
        remove |= m
    counts = {k: int(m.sum()) for k, m in masks.items()}
    counts["total"] = int(remove.sum())
    counts["before"] = N
    counts["after"] = N - int(remove.sum())
    return remove, counts, info


def summary(c):
    det = ", ".join(f"{k} {v:,}" for k, v in c.items() if k not in ("total", "before", "after"))
    return (f"removed {c['total']:,} Gaussians out of {c['before']:,} "
            f"({100 * c['total'] / max(c['before'], 1):.1f}%), {c['after']:,} left  [{det or 'no criterion'}]")


# ---------------------------------------------------------------------------
# 360° turn from the center of the camera path
# ---------------------------------------------------------------------------
def turn_cameras(views, n=8, tilts=(-30, 0, 30)):
    C = np.array([v.c2w[:3, 3] for v in views])
    # the camera position closest to the center of the path: surely empty space
    # (the mean of the positions can fall inside an object the camera walked around)
    center = C[np.argmin(np.linalg.norm(C - C.mean(0), axis=1))]
    up = np.array([0.0, 1.0, 0.0])  # the scene has Y up (step 3 of the pipeline)
    out = []
    for phi in tilts:
        for k in range(n):
            th, ph = 2 * math.pi * k / n, math.radians(phi)
            f = np.array([math.sin(th) * math.cos(ph), math.sin(ph), math.cos(th) * math.cos(ph)])
            r = np.cross(f, up)
            r /= np.linalg.norm(r)
            d = np.cross(f, r)
            c2w = np.eye(4)
            c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = r, d, f, center
            out.append(c2w)
    return out, len(tilts), n


def turn_360(render, views, file, shrink=3):
    """render(c2w 4×4, K 3×3, W, H) -> H×W×3 uint8 image. Saves a grid of rows × 8."""
    v0 = views[0]
    cams, rows, cols = turn_cameras(views)
    w, h = v0.W // shrink, v0.H // shrink
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, c2w in enumerate(cams):
        img = render(c2w, v0.K, v0.W, v0.H)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
    cv2.imwrite(str(file), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def sh_renderer(means, quats, scales, opac, colors, sh_degree, dev):
    from gsplat import rasterization

    @torch.no_grad()
    def render(c2w, K, W, H):
        img, _, _ = rasterization(
            means=means, quats=quats, scales=scales, opacities=opac, colors=colors,
            viewmats=torch.linalg.inv(torch.as_tensor(c2w, dtype=torch.float32, device=dev))[None],
            Ks=torch.as_tensor(K, dtype=torch.float32, device=dev)[None], width=W, height=H,
            sh_degree=sh_degree, packed=False)
        return (img[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return render


# ---------------------------------------------------------------------------
# From the command line, on a .ply
# ---------------------------------------------------------------------------
def read_ply(p, dev):
    from plyfile import PlyData
    el = PlyData.read(str(p))["vertex"]
    names = [q.name for q in el.properties]
    col = lambda pref: np.stack([np.asarray(el[n], np.float32) for n in sorted(
        (n for n in names if n.startswith(pref)), key=lambda n: int(n.rsplit("_", 1)[1]))], 1)
    N = len(el["x"])
    rest = col("f_rest_") if any(n.startswith("f_rest_") for n in names) else np.zeros((N, 0), np.float32)
    k = rest.shape[1] // 3
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    return {
        "means": t(np.stack([el["x"], el["y"], el["z"]], 1).astype(np.float32)),
        "sh0": t(col("f_dc_")[:, None, :]),
        "shN": t(rest.reshape(N, 3, k).transpose(0, 2, 1)),
        "opacities": t(np.asarray(el["opacity"], np.float32)),
        "scales": t(col("scale_")),
        "quats": t(col("rot_")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("ply", type=Path)
    ap.add_argument("--output", type=Path, help="default: <ply>_clean.ply next to the original")
    for k, v in Thresholds().__dict__.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a = ap.parse_args()
    s = Thresholds(**{k: getattr(a, k) for k in Thresholds().__dict__})
    output = a.output or a.ply.with_name(a.ply.stem + "_clean.ply")
    if output.exists():
        sys.exit(f"{output} already exists: choose another name with --output")
    sys.path.insert(0, str(ROOT / "third_party/gsplat/examples"))
    import contextlib, io
    from datasets.colmap import Parser
    from gsplat import export_splats
    dev = "cuda"
    with contextlib.redirect_stdout(io.StringIO()):
        parser = Parser(str(a.scene), factor=1, normalize=False, test_every=8)
    views = views_from_parser(parser, range(len(parser.image_names)))
    depth_dir = a.scene / "depth"
    depth_dir = depth_dir if depth_dir.is_dir() and any(depth_dir.glob("*.npy")) else None
    sp = read_ply(a.ply, dev)
    sh_deg = int(round(math.sqrt(sp["shN"].shape[1] + 1) - 1))
    args = lambda d: (d["means"], d["quats"], torch.exp(d["scales"]), torch.sigmoid(d["opacities"]))
    colors = lambda d: torch.cat([d["sh0"], d["shN"]], 1)
    before = output.with_name(output.stem + "_turn360_before.jpg")
    turn_360(sh_renderer(*args(sp), colors(sp), sh_deg, dev), views, before)
    remove, counts, info = criteria(*args(sp), views, parser, depth_dir, parser.points, s, dev)
    print(summary(counts))
    for k, v in info.items():
        print(f"  {k}: {v}")
    sp = {k: v[~remove] for k, v in sp.items()}
    turn_360(sh_renderer(*args(sp), colors(sp), sh_deg, dev), views, output.with_name(output.stem + "_turn360_after.jpg"))
    export_splats(means=sp["means"], scales=sp["scales"], quats=sp["quats"], opacities=sp["opacities"],
                  sh0=sp["sh0"], shN=sp["shN"], format="ply", save_to=str(output))
    print(f"written {output}")
    print(f"360° turn: {before} and _turn360_after.jpg")


if __name__ == "__main__":
    main()
