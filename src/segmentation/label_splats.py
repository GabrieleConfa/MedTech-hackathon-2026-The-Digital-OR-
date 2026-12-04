"""Transfer the SAM masks onto the 3DGS PLY with visible multi-view votes (CPU only, numpy).

For each chosen view, every Gaussian centre is projected into the image. It votes only where
it is visible: its depth must agree (within --depth-tolerance) with the surface at that pixel.
The surface comes from a low-resolution CPU depth buffer that composites the Gaussians front to
back (discs with a Gaussian falloff) and keeps the depth where the alpha reaches 0.5. This
replaces gsplat's CUDA depth render; it is an approximation, mostly at object edges. A
Gaussian is labelled when it was visible in >= --min-views views and inside the mask in
>= --agreement of them.

Outputs in --out: labels.npy (1 = object, row order of the PLY), <ply>_<prompt>.ply (same PLY,
object painted red), geometry.json (status, counts, median point), check_*.jpg (masked frame
next to the depth-buffer colour render: the outlines should match).
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_io import columns, digest, load_json, new_output, save_json, sigmoid, vertices

SH_C0 = 0.28209479177387814
XYZ = ("x", "y", "z")
DC = ("f_dc_0", "f_dc_1", "f_dc_2")
NEAR = 0.01


def choose_views(candidates, limit):
    """Spread successful detections across camera positions and optical axes."""
    if not candidates:
        return []
    poses = np.asarray([frame["camtoworld"] for frame in candidates])
    centers = poses[:, :3, 3]
    span = max(np.linalg.norm(np.ptp(centers, axis=0)), 1e-8)
    features = np.column_stack(((centers - centers.mean(axis=0)) / span, poses[:, :3, 2]))
    current = max(range(len(candidates)), key=lambda i: candidates[i]["score"])
    nearest = np.full(len(candidates), np.inf)
    chosen = []
    for _ in range(min(limit, len(candidates))):
        chosen.append(current)
        dist = np.linalg.norm(features - features[current], axis=1)
        nearest = np.minimum(nearest, dist)
        nearest[chosen] = -1
        current = int(np.argmax(nearest))
        if nearest[current] < 1e-4:
            break
    return [candidates[i] for i in chosen]


def project(xyz, w2c, K, width, height):
    """Row ids, pixel u, v (float) and camera-axis depth of the centres inside the image."""
    cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    ids = np.flatnonzero(cam[:, 2] > NEAR)
    z = cam[ids, 2]
    u = (K[0, 0] * cam[ids, 0] + K[0, 1] * cam[ids, 1]) / z + K[0, 2]
    v = K[1, 1] * cam[ids, 1] / z + K[1, 2]
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return ids[inside], u[inside], v[inside], z[inside]


def depth_buffer(ids, u, v, z, alpha, sigma_px, radius_sigmas, max_radius, width, height):
    """Median depth and its Gaussian per pixel (inf / -1 where coverage stays below 50 %).

    Each Gaussian adds a disc of radius radius_sigmas * sigma_px (capped at max_radius) whose
    alpha falls off like a 2D Gaussian. Per pixel, contributions are composited front to back
    and the depth where the accumulated alpha reaches 0.5 is kept. This is a CPU stand-in for
    gsplat's depth render with an alpha >= 0.5 test; ellipses are approximated by discs.
    """
    sigma_px = np.maximum(sigma_px, 0.5)  # sub-pixel Gaussians still cover their own pixel
    radius = np.minimum(np.ceil(radius_sigmas * sigma_px), max_radius).astype(np.intp)
    max_r = int(radius.max()) if len(radius) else -1
    pix, depth, weight, owner = [], [], [], []
    for oy in range(-max_r, max_r + 1):
        for ox in range(-max_r, max_r + 1):
            d2 = ox * ox + oy * oy
            sel = np.flatnonzero(radius * radius >= d2)
            uu, vv = u[sel] + ox, v[sel] + oy
            ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            sel = sel[ok]
            pix.append(vv[ok] * width + uu[ok])
            depth.append(z[sel])
            weight.append(alpha[sel] * np.exp(-0.5 * d2 / sigma_px[sel] ** 2))
            owner.append(ids[sel])
    front = np.full(width * height, np.inf, dtype=np.float64)
    front_id = np.full(width * height, -1, dtype=np.int64)
    if max_r >= 0:
        pix, depth = np.concatenate(pix), np.concatenate(depth)
        weight, owner = np.concatenate(weight), np.concatenate(owner)
        order = np.lexsort((depth, pix))  # by pixel, then front to back
        pix, depth, owner = pix[order], depth[order], owner[order]
        log_t = np.log1p(-np.clip(weight[order], 0.0, 0.99))
        total = np.cumsum(log_t)
        starts = np.flatnonzero(np.r_[True, pix[1:] != pix[:-1]])
        lengths = np.diff(np.r_[starts, len(pix)])
        within = total - np.repeat(total[starts] - log_t[starts], lengths)  # per pixel, inclusive
        hit = np.flatnonzero(within <= np.log(0.5))  # transmittance <= 0.5: alpha >= 0.5
        first = hit[np.unique(pix[hit], return_index=True)[1]]
        front[pix[first]] = depth[first]
        front_id[pix[first]] = owner[first]
    return front.reshape(height, width), front_id.reshape(height, width)


def render_and_vote(points, xyz, views, views_dir, masks_dir, out, args):
    opacity = sigmoid(points["opacity"])
    eligible = opacity >= 0.01
    max_scale = np.exp(columns(points, [f"scale_{i}" for i in range(3)]).max(axis=1))
    colors = np.clip(0.5 + SH_C0 * columns(points, DC), 0, 1)
    seen = np.zeros(len(xyz), dtype=np.uint32)
    positive = np.zeros_like(seen)
    for index, frame in enumerate(views):
        w, h = frame["width"], frame["height"]
        K = np.asarray(frame["K"], dtype=np.float64)
        w2c = np.linalg.inv(np.asarray(frame["camtoworld"], dtype=np.float64))
        with Image.open(masks_dir / frame["mask"]) as source:
            mask = np.array(source.convert("L")) > 0
        if mask.shape != (h, w):
            raise ValueError(f"Mask size does not match the view for {frame['id']}.")

        ids, u, v, z = project(xyz, w2c, K, w, h)
        # The depth buffer runs at a lower resolution: Gaussian discs shrink with it, so a
        # surface is covered with few disc offsets. Mask lookups stay at full resolution.
        s = min(1.0, args.depth_width / w)
        wd, hd = max(1, int(np.ceil(w * s))), max(1, int(np.ceil(h * s)))
        ud = np.minimum((u * s).astype(np.intp), wd - 1)
        vd = np.minimum((v * s).astype(np.intp), hd - 1)
        occ = eligible[ids]
        sigma_px = K[0, 0] * s * max_scale[ids[occ]] / z[occ]
        front, front_id = depth_buffer(ids[occ], ud[occ], vd[occ], z[occ], opacity[ids[occ]],
                                       sigma_px, args.splat_sigma, args.max_radius, wd, hd)

        zf = front[vd, ud]
        visible = np.isfinite(zf) & (np.abs(z - zf) <= args.depth_tolerance * zf) & eligible[ids]
        vis_ids = ids[visible]
        seen[vis_ids] += 1
        positive[vis_ids] += mask[v[visible].astype(np.intp), u[visible].astype(np.intp)]

        if index < 3:
            with Image.open(views_dir / frame["rgb"]) as source:
                overlay = np.array(source.convert("RGB"), dtype=np.float32)
            overlay[mask] = 0.5 * overlay[mask] + [120, 0, 0]
            render = np.zeros((hd, wd, 3), dtype=np.uint8)
            hit = front_id >= 0
            render[hit] = (colors[front_id[hit]] * 255).astype(np.uint8)
            render = np.asarray(Image.fromarray(render).resize((w, h), Image.Resampling.NEAREST))
            Image.fromarray(np.concatenate((overlay.astype(np.uint8), render), axis=1)).save(
                out / f"check_{frame['id']}.jpg", quality=90)
        print(f"{index + 1}/{len(views)} {frame['source']}: {len(vis_ids)} visible Gaussians",
              flush=True)
    return seen, positive


def largest_cluster(xyz, selected, voxel):
    """Keep only the biggest 3D group of selected Gaussians (26-connected voxels of size voxel).

    The prompt names one physical object; SAM 3 sometimes also matches look-alikes in a few
    views (e.g. ceiling vents for "white box"). Those land elsewhere in the room as separate
    groups, so the group holding most of the selected Gaussians is the object.
    """
    from scipy import ndimage

    ids = np.flatnonzero(selected)
    if voxel <= 0 or len(ids) == 0:
        return selected, 0
    cell = np.floor(xyz[ids] / voxel).astype(np.int64)
    cell -= cell.min(axis=0)
    grid = np.zeros(cell.max(axis=0) + 1, dtype=bool)
    grid[tuple(cell.T)] = True
    labels, count = ndimage.label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    if count <= 1:
        return selected, 0
    per_point = labels[tuple(cell.T)]
    keep = np.bincount(per_point).argmax()  # label 0 never occurs for occupied cells
    out = np.zeros_like(selected)
    out[ids[per_point == keep]] = True
    return out, int(len(ids) - out.sum())


def save_highlight(source, destination, selected):
    shutil.copyfile(source, destination)
    table = vertices(destination, mode="r+")
    target_rgb = np.array([1.0, 0.09, 0.02])
    for field, value in zip(DC, (target_rgb - 0.5) / SH_C0):
        table[field][selected] = value
    for field in table.dtype.names:
        if field.startswith("f_rest_"):
            table[field][selected] = 0
    table.flush()
    del table


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("ply", "views", "masks", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--max-views", type=int, default=16)
    parser.add_argument("--min-views", type=int, default=3)
    parser.add_argument("--agreement", type=float, default=0.7)
    parser.add_argument("--min-area", type=float, default=0.001)
    parser.add_argument("--depth-tolerance", type=float, default=0.04,
                        help="relative depth difference that still counts as the front surface")
    parser.add_argument("--splat-sigma", type=float, default=2.0,
                        help="disc radius in multiples of the Gaussian's largest scale")
    parser.add_argument("--max-radius", type=int, default=8,
                        help="disc radius cap in depth-buffer pixels")
    parser.add_argument("--depth-width", type=int, default=320,
                        help="width of the CPU depth buffer (lower = faster, coarser)")
    parser.add_argument("--cluster-voxel", type=float, default=0.01,
                        help="keep only the largest connected group; voxel size as a fraction of "
                             "the room diagonal (0 = keep every group)")
    parser.add_argument("--meters-per-unit", type=float, help="measured scale of this PLY")
    parser.add_argument("--same-frame-ply", action="store_true",
                        help="allow a PLY other than the exported one, e.g. a retrained splat of the same "
                             "COLMAP run in the same coordinates (views and masks must still match)")
    args = parser.parse_args()
    if not 1 <= args.min_views <= args.max_views or not 0 < args.agreement <= 1:
        parser.error("Need 1 <= min-views <= max-views and 0 < agreement <= 1.")
    if not 0 <= args.min_area <= 1 or not 0 < args.depth_tolerance < 1:
        parser.error("Check --min-area and --depth-tolerance.")
    if args.splat_sigma < 0 or args.max_radius < 0 or args.depth_width < 16:
        parser.error("Check --splat-sigma, --max-radius and --depth-width.")
    if not 0 <= args.cluster_voxel < 1:
        parser.error("--cluster-voxel must be in [0, 1).")
    if args.meters_per_unit is not None and not 0 < args.meters_per_unit < np.inf:
        parser.error("The scale must be positive and finite.")
    views_path = args.views / "views.json"
    manifest = load_json(views_path)
    masks = load_json(args.masks / "masks.json")
    if masks["views_sha256"] != digest(views_path):
        parser.error("views and masks must come from the same export.")
    if manifest["ply_sha256"] != digest(args.ply):
        if not args.same_frame_ply:
            parser.error("PLY, views and masks must come from the same export "
                         "(use --same-frame-ply for a retrained splat of the same COLMAP run).")
        # The cameras come from the COLMAP run, not from the PLY: a splat retrained from the
        # same run lives in the same coordinates, so the views and masks still apply. The
        # labels are computed for THIS PLY (its own depth buffers), not copied.
        print("note: --same-frame-ply: labelling a PLY other than the one the views were exported "
              "from; it must be in the same coordinates (same COLMAP run, no normalization change).")
    frames = {record["id"]: record for record in manifest["views"]}
    candidates = [dict(frames[m["id"]], **{k: m[k] for k in ("mask", "score", "area")})
                  for m in masks["frames"] if m["area"] > 0 and m["area"] >= args.min_area]
    selected_views = choose_views(candidates, args.max_views)
    points = vertices(args.ply)
    xyz = columns(points, XYZ)
    with new_output(args.out) as out:
        selected = np.zeros(len(points), dtype=bool)
        status, dropped = "insufficient_views", 0
        if len(selected_views) >= args.min_views:
            seen, hits = render_and_vote(points, xyz, selected_views, args.views, args.masks,
                                         out, args)
            selected = (seen >= args.min_views) & (hits >= args.agreement * seen)
            opaque = xyz[sigmoid(points["opacity"]) >= 0.3]
            diagonal = float(np.linalg.norm(np.percentile(opaque, 99, axis=0)
                                            - np.percentile(opaque, 1, axis=0)))
            selected, dropped = largest_cluster(xyz, selected, args.cluster_voxel * diagonal)
            if dropped:
                print(f"Dropped {dropped} Gaussians outside the largest group (look-alikes).")
            status = "detected" if np.any(selected) else "insufficient_agreement"
        np.save(out / "labels.npy", selected.astype(np.uint8))
        slug = "".join(c if c.isalnum() else "_" for c in masks["prompt"].lower()).strip("_")
        save_highlight(args.ply, out / f"{args.ply.stem}_{slug or 'object'}.ply", selected)
        center = np.median(xyz[selected], axis=0).tolist() if np.any(selected) else None
        save_json(out / "geometry.json", {
            "status": status, "prompt": masks["prompt"], "ply_sha256": digest(args.ply),  # the PLY actually labelled
            "coordinates": "source PLY", "meters_per_unit": args.meters_per_unit,
            "gaussian_count": len(selected), "robot_count": int(selected.sum()),
            "dropped_outside_largest_group": dropped,
            "robot_median_xyz": center, "used_view_ids": [v["id"] for v in selected_views],
            "min_views": args.min_views, "agreement": args.agreement,
            "depth_tolerance": args.depth_tolerance})
    print(f"{status}: {selected.sum()} / {len(points)} Gaussians. Output: {args.out}")


if __name__ == "__main__":
    main()
