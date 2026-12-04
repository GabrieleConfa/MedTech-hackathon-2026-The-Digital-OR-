"""Verify every cleaned splat of a run and write REPORT.md.

What:  for every output folder in <run-dir> (each holds result.json and one cleaned PLY):
         1. coordinate check - every kept Gaussian must exist in the input with bit-identical
            values in every property, the property names/order/dtypes and header must be the
            input's, there must be no new or duplicated Gaussians, and the original row order
            must be kept. Any violation is reported as FAIL and the script exits with code 1.
         2. numbers - Gaussians before/after, % removed, file size, bounding box before/after,
            and (with --object-labels) how many Gaussians of the segmented objects survived.
         3. views without a GPU - top, front and side scatter images of the Gaussian centres
            (coloured by their base colour) before and after, plus a difference view with the
            removed centres in red.
         4. training-camera renders - if a CUDA GPU with gsplat is available it would be the
            reference renderer; this laptop has none, so the views are rendered with
            SplatTransform's WebGPU rasterizer instead (any GPU). Skipped cleanly when neither
            works. Each row: real photo | input render | cleaned render.
         5. REPORT.md with the table, the images and the recommendation.
Why:   the cleanup may only delete Gaussians (robot detection and Unity measurements depend on
       the coordinates). This script checks that independently of how the output was made,
       and shows whether anything important disappeared.
How it connects: run after clean_cpu.py / run_splat_transform.ps1. Reads the input read-only.

Usage:
  .venv/Scripts/python.exe tools/splat_cleanup/verify_and_report.py --input <in.ply> \
      --run-dir outputs/splat_cleanup/<run-id> [--dataset data/sala_aruco_v2] \
      [--object-labels robot_arm=outputs/seg_aruco/result_arm/labels.npy ...] \
      [--recommendation-file <md>]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import plyio

# Orthographic views: (name, horizontal axis, vertical axis, depth axis, flip vertical, caption).
# The splat is Y-up (checked for sala_aruco_v2), so "top" looks down the Y axis.
VIEWS = [
    ("top", 0, 2, 1, False, "top (x right, z down; looking down -y)"),
    ("front", 0, 1, 2, True, "front (x right, y up; looking along -z)"),
    ("side", 2, 1, 0, True, "side (z right, y up; looking along -x)"),
]
VIEW_SIZE = 640          # pixels along the longer axis of each view
BACKGROUND = (24, 24, 24)


# ----------------------------------------------------------------------------- verification
def verify(source, src_ply, out_path, kept_file):
    """Strict check that `out_path` is a pure deletion of `source`. Returns (ok, notes, index)."""
    out_ply, out = plyio.read_splat(out_path)
    notes = []
    if plyio.property_names(out) != plyio.property_names(source):
        notes.append("property names/order differ from the input")
    if out.dtype != source.dtype:
        notes.append("property dtypes differ from the input")
    if list(out_ply.comments) != list(src_ply.comments):
        notes.append("header comments differ (cosmetic)")
    if notes and notes != ["header comments differ (cosmetic)"]:
        return False, notes, None, out
    index = plyio.match_rows(source, out, plyio.property_names(source))
    if (index < 0).any():
        notes.append(f"{int((index < 0).sum())} Gaussians are new or changed (no bit-identical "
                     "input row)")
    elif np.any(np.diff(index) <= 0):
        notes.append("row order changed or rows duplicated")
    if kept_file.exists() and not (index < 0).any():
        kept = np.load(kept_file)
        if not np.array_equal(kept, index):
            notes.append("kept_indices.npy does not match the rows found in the file")
    ok = not any(n for n in notes if "cosmetic" not in n)
    return ok, notes, index, out


# ----------------------------------------------------------------------------- views
def view_frame(xyz):
    """Common pixel frame for all views: 0.5-99.5 % box of the INPUT centres + 5 % margin.

    Using the input's frame for every image makes before/after directly comparable; centres
    outside it (far floaters) are counted, not drawn.
    """
    lo, hi = np.percentile(xyz, 0.5, axis=0), np.percentile(xyz, 99.5, axis=0)
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def rasterize(xyz, rgb, frame, view, highlight=None):
    """Draw centres as 1-pixel dots, nearest last. Returns (PIL image, centres outside frame)."""
    _, u_ax, v_ax, d_ax, flip, _ = view
    lo, hi = frame
    span_u, span_v = hi[u_ax] - lo[u_ax], hi[v_ax] - lo[v_ax]
    scale = VIEW_SIZE / max(span_u, span_v)
    w, h = int(np.ceil(span_u * scale)), int(np.ceil(span_v * scale))
    u = ((xyz[:, u_ax] - lo[u_ax]) * scale).astype(np.int64)
    v = ((xyz[:, v_ax] - lo[v_ax]) * scale).astype(np.int64)
    if flip:
        v = h - 1 - v
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:] = BACKGROUND
    # Depth: the viewer looks from the +depth side for top/side, from +z for front, so a larger
    # depth coordinate is nearer and must be drawn last.
    order = np.argsort(xyz[inside, d_ax], kind="stable")
    ui, vi, ci = u[inside][order], v[inside][order], rgb[inside][order]
    img[vi, ui] = (ci * 255).astype(np.uint8)
    if highlight is not None:  # removed centres in red, drawn on top of everything else
        hm = highlight & inside
        img[v[hm], u[hm]] = (230, 30, 30)
    return Image.fromarray(img), int((~inside).sum())


def label(img, text):
    """Write a caption in the top-left corner (PIL's default bitmap font, no extra files)."""
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 7 * len(text) + 8, 14], fill=(0, 0, 0))
    draw.text((4, 2), text, fill=(255, 255, 255))
    return img


def grid(rows):
    """Paste a list of rows (lists of equally tall PIL images) into one image with 4 px gaps."""
    gap = 4
    width = max(sum(i.width for i in r) + gap * (len(r) - 1) for r in rows)
    height = sum(max(i.height for i in r) for r in rows) + gap * (len(rows) - 1)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    y = 0
    for r in rows:
        x = 0
        for i in r:
            canvas.paste(i, (x, y))
            x += i.width + gap
        y += max(i.height for i in r) + gap
    return canvas


def view_sheet(xyz, rgb, kept_mask, frame, out_png):
    """3 x 3 sheet: rows = top/front/side; columns = before, after, removed in red."""
    rows, outside = [], {}
    removed = ~kept_mask
    dim = rgb * 0.35  # kept points dimmed in the difference view so red stands out
    for view in VIEWS:
        before, out_b = rasterize(xyz, rgb, frame, view)
        after, _ = rasterize(xyz[kept_mask], rgb[kept_mask], frame, view)
        diff, _ = rasterize(xyz, dim, frame, view,
                            highlight=removed)
        outside[view[0]] = out_b
        rows.append([label(before, f"before - {view[5]}"), label(after, "after"),
                     label(diff, "removed (red)")])
    grid(rows).save(out_png)
    return outside


# ----------------------------------------------------------------------------- renders
def pick_cameras(dataset, names, count):
    """Training cameras for the renders: the given image names, or `count` evenly spaced."""
    sys.path.insert(0, str(REPO / "src" / "segmentation"))
    from colmap_io import load_scene  # local module of the segmentation pipeline

    scene = load_scene(Path(dataset), 1, False)
    if names:
        chosen = [scene.image_names.index(n) for n in names]
    else:
        chosen = np.linspace(0, len(scene.image_names) - 1, count).round().astype(int).tolist()
    cams = []
    for i in chosen:
        c2w = scene.camtoworlds[i]
        cam_id = scene.camera_ids[i]
        K, (w, h) = scene.Ks[cam_id], scene.sizes[cam_id]
        # OpenCV camera axes: +x right, +y down, +z forward. SplatTransform wants a position,
        # a target point and an up vector in world coordinates.
        pos, fwd, down = c2w[:3, 3], c2w[:3, 2], c2w[:3, 1]
        # SplatTransform (like SuperSplat / PlayCanvas) turns PLY data by 180 degrees about Z on
        # load, so the camera has to be turned the same way: (x, y, z) -> (-x, -y, z). Checked
        # on img_0201: with this the render matches the photo; without it the camera looks
        # into the void. This only affects the preview camera, never the PLY files.
        to_viewer = np.diag([-1.0, -1.0, 1.0])
        pos, fwd, down = to_viewer @ pos, to_viewer @ fwd, to_viewer @ down
        cams.append({"name": scene.image_names[i], "photo": scene.full_paths[i],
                     "position": pos.tolist(), "target": (pos + fwd).tolist(),
                     "up": (-down).tolist(), "fov": float(np.degrees(2 * np.arctan(h / (2 * K[1, 1])))),
                     "aspect": w / h})
    return cams


def render_track(ply_path, cams, width, workdir):
    """Render all cameras of one PLY in one SplatTransform call. Returns PIL images or raises."""
    st = HERE / "node_modules" / ".bin" / ("splat-transform.cmd" if sys.platform == "win32"
                                           else "splat-transform")
    if not st.exists():
        raise RuntimeError("SplatTransform not installed in tools/splat_cleanup")
    height = round(width / cams[0]["aspect"])
    track = {"frameRate": 1, "frames": [{k: c[k] for k in ("position", "target", "up", "fov")}
                                        for c in cams]}
    track_file = workdir / "track.json"
    track_file.write_text(json.dumps(track), encoding="utf-8")
    out = workdir / "frame.webp"
    cmd = [str(st), "-w", "--no-tty", "-q", str(ply_path), "--camera-track", str(track_file),
           "--resolution", f"{width}x{height}", "--camera-near", "0.05", str(out)]
    run = subprocess.run(cmd, capture_output=True, text=True, check=False)  # exit code read below
    if run.returncode != 0:
        raise RuntimeError((run.stderr or run.stdout).strip()[-500:])
    frames = sorted(workdir.glob("frame.*.webp"))
    if len(frames) != len(cams):
        raise RuntimeError(f"expected {len(cams)} frames, got {len(frames)}")
    images = [Image.open(f).convert("RGB") for f in frames]
    for f in frames:
        f.unlink()
    return images


def gpu_renderer_note():
    """Explain which renderer is used for the camera views."""
    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:  # noqa: BLE001  (any import/driver problem just means 'no CUDA')
        cuda = False
    try:
        import gsplat  # noqa: F401
        has_gsplat = True
    except Exception:  # noqa: BLE001  (gsplat may fail on import without CUDA)
        has_gsplat = False
    if cuda and has_gsplat:
        return "CUDA and gsplat are available; renders below use SplatTransform for consistency."
    return (f"No CUDA GPU (torch.cuda.is_available() = {cuda}, gsplat importable = {has_gsplat}),"
            " so gsplat cannot render here; the camera views are rendered with SplatTransform's"
            " WebGPU rasterizer on the local GPU instead.")


# ----------------------------------------------------------------------------- report
def bbox(xyz):
    return xyz.min(axis=0).round(3).tolist(), xyz.max(axis=0).round(3).tolist()


def st_filter_counts(log_file):
    """Per-filter 'removed' counts from a SplatTransform log (rounded by SplatTransform)."""
    counts, current = {}, None
    if not log_file.exists():
        return counts
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if text.startswith("▸ Filter"):
            current = text[len("▸ Filter"):].strip()
        elif text.startswith("· removed") and current:
            counts[current] = text[len("· removed"):].replace("gaussians", "").strip()
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, help="COLMAP dataset for training-camera renders")
    parser.add_argument("--render-images", default="", help="comma-separated image names")
    parser.add_argument("--render-count", type=int, default=4)
    parser.add_argument("--render-width", type=int, default=480)
    parser.add_argument("--object-labels", nargs="*", default=[],
                        help="name=labels.npy (1 per input row) to count surviving object Gaussians")
    parser.add_argument("--recommendation-file", type=Path)
    args = parser.parse_args()
    run = args.run_dir
    img_dir = run / "images"
    img_dir.mkdir(exist_ok=True)

    src_ply, source = plyio.read_splat(args.input)
    xyz_all = plyio.positions(source)
    rgb_all = plyio.base_colors(source)
    finite = np.isfinite(xyz_all).all(axis=1)
    frame = view_frame(xyz_all[finite])
    labels = {}
    for spec in args.object_labels:
        name, _, path = spec.partition("=")
        labels[name] = np.load(path).astype(bool)
    before_box = bbox(xyz_all[finite])

    folders = sorted(p for p in run.iterdir() if (p / "result.json").exists())
    order = {"gentle": 0, "default": 1, "aggressive": 2}
    folders.sort(key=lambda p: (json.loads((p / "result.json").read_text())["route"],
                                order.get(json.loads((p / "result.json").read_text())["preset"], 9),
                                p.name))
    rows, all_ok = [], True
    for folder in folders:
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        out_path = folder / result["output"]
        ok, notes, index, out = verify(source, src_ply, out_path, folder / "kept_indices.npy")
        all_ok &= ok
        kept_mask = np.zeros(len(source), dtype=bool)
        if index is not None and (index >= 0).all():
            kept_mask[index] = True
        sheet = img_dir / f"views_{folder.name}.png"
        outside = view_sheet(xyz_all[finite], rgb_all[finite], kept_mask[finite], frame, sheet)
        xyz_out = plyio.positions(out)
        row = {
            "folder": folder.name, "route": result["route"], "preset": result["preset"],
            "file": str(out_path), "before": len(source), "after": len(out),
            "removed_percent": round(100.0 * (len(source) - len(out)) / len(source), 2),
            "size_mb": round(out_path.stat().st_size / 2**20, 1),
            "bbox_after": bbox(xyz_out), "verified": ok, "notes": notes,
            "views": sheet.relative_to(run).as_posix(), "outside_frame": outside,
            "objects": {n: [int((lab & kept_mask).sum()), int(lab.sum())]
                        for n, lab in labels.items()},
            "filters": result.get("removed") or st_filter_counts(folder / "splat_transform_log.txt"),
            "command": result.get("command", ""), "parameters": result.get("parameters"),
            "raw_output_check": result.get("raw_output_check"),
        }
        rows.append(row)
        status = "PASS" if ok else "FAIL"
        print(f"{status} {folder.name}: {row['after']:,} of {row['before']:,} kept "
              f"({row['removed_percent']} % removed), {row['size_mb']} MB, "
              f"objects {row['objects']} {'; '.join(notes)}")

    # Training-camera renders (optional).
    render_note, renders = gpu_renderer_note(), {}
    if args.dataset:
        try:
            cams = pick_cameras(args.dataset, [n for n in args.render_images.split(",") if n],
                                args.render_count)
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                base = render_track(args.input, cams, args.render_width, tmp)
                for row in rows:
                    cleaned = render_track(row["file"], cams, args.render_width, tmp)
                    sheet_rows = []
                    for cam, b, c in zip(cams, base, cleaned):
                        photo = Image.open(cam["photo"]).convert("RGB").resize(b.size)
                        sheet_rows.append([label(photo, f"photo {cam['name']}"),
                                           label(b, "input render"),
                                           label(c, f"{row['folder']} render")])
                    out_png = img_dir / f"renders_{row['folder']}.png"
                    grid(sheet_rows).save(out_png)
                    renders[row["folder"]] = out_png.relative_to(run).as_posix()
            print(f"renders: {len(renders)} sheets ({len(cams)} training cameras each)")
        except Exception as error:  # noqa: BLE001  (rendering is optional: report and continue)
            render_note += f" Rendering was skipped: {error}"
            print("renders skipped:", error)
    else:
        render_note += " No --dataset given, so no camera renders."

    write_report(run, args, rows, renders, render_note, before_box, all_ok)
    (run / "verification.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"report: {run / 'REPORT.md'}")
    if not all_ok:
        sys.exit("FAIL: at least one output is not a pure deletion of the input (see REPORT.md)")


def write_report(run, args, rows, renders, render_note, before_box, all_ok):
    """REPORT.md: input summary, table, per-output details, images, recommendation."""
    inspect_file = run / "input" / "inspect.json"
    info = json.loads(inspect_file.read_text()) if inspect_file.exists() else {}
    object_names = list(rows[0]["objects"]) if rows else []
    lines = [
        f"# Splat cleanup report: {run.name}", "",
        f"Input: `{args.input}` (never modified)  ",
        (f"Gaussians: {info.get('gaussians', rows[0]['before'] if rows else '?'):,}, "
        f"SH degree {info.get('sh_degree', '?')}, {len(info.get('properties', []))} properties, "
        f"{info.get('file_size_mb', '?')} MB  "),
        f"Bounding box before: min {before_box[0]}, max {before_box[1]}", "",
        ("Opacity is stored as a logit and scales as logarithms in the 3DGS PLY; all thresholds "
        "below are applied after the sigmoid / exp."), "",
        "![input histograms](input/histograms.png)", "",
        "## Verification", "",
        ("All outputs **PASS**: every kept Gaussian is bit-identical to its input row (all "
         "properties), property order/dtypes are the input's, no new or duplicated Gaussians, "
         "original row order kept. Coordinates are unchanged by construction.")
        if all_ok else "**At least one output FAILED the coordinate check: do not use it.**", "",
        "## Results", "",
        "| output | route | preset | after | removed | size MB | bbox after (min / max) | "
        + "".join(f"{n} kept | " for n in object_names) + "check |",
        "|---|---|---|---|---|---|---|" + "---|" * len(object_names) + "---|",
    ]
    for r in rows:
        objs = "".join(f"{k} / {t} | " for k, t in r["objects"].values())
        lines.append(f"| `{r['folder']}` | {r['route']} | {r['preset']} | {r['after']:,} | "
                     f"{r['removed_percent']} % | {r['size_mb']} | {r['bbox_after'][0]} / "
                     f"{r['bbox_after'][1]} | {objs}{'PASS' if r['verified'] else 'FAIL'} |")
    if args.recommendation_file and args.recommendation_file.exists():
        lines += ["", "## Recommendation", "", args.recommendation_file.read_text(encoding="utf-8")]
    lines += ["", "## Camera views", "", render_note, ""]
    for r in rows:
        lines += [f"## `{r['folder']}`", "",
                  f"File: `{r['file']}`  ",
                  f"Removed per filter: `{json.dumps(r['filters'])}`  "]
        if r["command"]:
            lines.append(f"Command: `{r['command']}`  ")
        if r.get("raw_output_check"):
            raw = r["raw_output_check"]
            lines.append(f"Raw SplatTransform output: {raw['rows_with_changed_opacity_bits']:,} "
                         f"re-encoded opacities (max logit difference "
                         f"{raw['max_opacity_logit_difference']:.2g}), property order changed: "
                         f"{raw['property_order_changed']}; the file above uses the original rows.  ")
        if r["notes"]:
            lines.append(f"Notes: {'; '.join(r['notes'])}  ")
        lines += ["", (f"Centres outside the drawn area (far floaters, not shown): "
                      f"{r['outside_frame']}"), "", f"![views]({r['views']})", ""]
        if r["folder"] in renders:
            lines += [f"![renders]({renders[r['folder']]})", ""]
    (run / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
