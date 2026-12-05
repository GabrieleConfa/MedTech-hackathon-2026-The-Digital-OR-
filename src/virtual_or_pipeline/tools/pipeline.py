"""Full pipeline (v1): video -> frames -> COLMAP -> upright scene (optionally in meters) -> gsplat -> .ply

The v2 pipeline (pipeline_v2_processed.sh) is the one to use. This file is kept because v2
imports its helper functions; v1 can still run on its own from the project folder:

    pixi run -e gpu --frozen python tools/pipeline.py VIDEO STEPS FPS [options]

Examples:
    pixi run -e gpu --frozen python tools/pipeline.py videos/room.mp4 7000 3
    pixi run -e gpu --frozen python tools/pipeline.py videos/room.mp4 30000 3 --name room_final --scale 12.0 31.5 2.00

Every run creates a NEW folder in data/ and never overwrites anything.
The v2 pipeline (tools/v2/pipeline_v2.py) reuses the helper functions of this file.
"""
import argparse
import contextlib
import glob
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRAINER = ROOT / "third_party/gsplat/examples/simple_trainer.py"
TRAIN = ROOT / "tools/train.py"  # simple_trainer + training/evaluation curves

SCALE_HELP = """\
--scale T_A T_B METERS (repeatable): to get the scene in meters.
  While filming, stop for ~2 s with the phone on a mark A on the floor, then on
  a mark B at a known distance (measured with a tape), holding the phone the same
  way. T_A and T_B are the video seconds when you stand still on A and on B.
  With two pairs (--scale ... --scale ...) the script checks that they agree.
  Without --scale the scene is upright (Y up) but not in meters."""


def parse():
    p = argparse.ArgumentParser(
        description="Video -> COLMAP -> gsplat -> .ply (upright scene, Y up).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=SCALE_HELP,
    )
    p.add_argument("video", help="path of the video")
    p.add_argument("steps", type=int, help="training steps: 7000 for a test, 30000 for the final version")
    p.add_argument("fps", type=float, help="frames extracted per second: aim for 150-250 frames in total")
    p.add_argument("--name", help="folder in data/ (default: video name; if it exists, _2, _3... is appended)")
    p.add_argument("--max-side", type=int, default=1600, help="maximum long side of the frames in px (default 1600)")
    p.add_argument("--cap-max", type=int, default=1_000_000,
                   help="maximum number of Gaussians (default 1000000; 500000 if the GPU runs out of memory)")
    p.add_argument("--scale", nargs=3, action="append", metavar=("T_A", "T_B", "METERS"),
                   help="video seconds on mark A and on mark B, distance in meters (see below)")
    p.add_argument("--curve-points", type=int, default=15,
                   help="how many times to measure training and evaluation error during training, "
                        "for the diagnostics plots (default 15, ~3 s each; 1 = only at the end)")
    return p.parse_args()


def curve_steps(steps, n):
    """n roughly evenly spaced steps, rounded to 100; the last one is `steps`."""
    v = {max(100, round(steps * i / n / 100) * 100) for i in range(1, max(n, 1))}
    return sorted(x for x in v if x < steps) + [steps]


def title(text):
    print(f"\n=== {text}", flush=True)


def fail(msg, log=None):
    print(f"\nERROR: {msg}", file=sys.stderr)
    if log and Path(log).exists():
        print(f"--- last lines of {log}:", file=sys.stderr)
        print("".join(Path(log).read_text(errors="replace").splitlines(True)[-15:]), file=sys.stderr)
    sys.exit(1)


def run_cmd(cmd, log, what):
    """Runs cmd with its output in the log file; stops the pipeline if it fails. Returns the seconds taken."""
    t = time.time()
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        fail(f"{what} failed", log)
    return time.time() - t


def load_model(model):
    from pycolmap import SceneManager  # rmbrualla's pycolmap, in the gpu environment
    with contextlib.redirect_stdout(io.StringIO()):  # hides a harmless warning
        sc = SceneManager(str(model))
    sc.load_images()
    return sc


def down_angle(model, axis):
    """Angle between the average 'down' of the cameras and the given axis (+1 = +Y, -1 = -Y)."""
    sc = load_model(model)
    g = np.mean([i.R()[1] for i in sc.images.values()], axis=0)
    g /= np.linalg.norm(g)
    return float(np.degrees(np.arccos(np.clip(axis * g[1], -1, 1))))


def ranges(numbers):
    """[3, 4, 5, 9] -> "3-5, 9"."""
    r = []
    for n in numbers:
        if r and n == r[-1][1] + 1:
            r[-1][1] = n
        else:
            r.append([n, n])
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in r) or "none"


def main():
    a = parse()
    t0 = time.time()
    times = {}
    video = Path(a.video).resolve()
    if not video.is_file():
        fail(f"video not found: {video}")
    if not TRAINER.is_file():
        fail("the gsplat scripts are missing. Run ./setup.sh, or:\n  git clone --depth 1 --branch v1.5.3 "
             "https://github.com/nerfstudio-project/gsplat.git third_party/gsplat")

    # --- new folder ---
    base = a.name or video.stem
    S = ROOT / "data" / base
    k = 2
    while S.exists():
        S = ROOT / "data" / f"{base}_{k}"
        k += 1
    for d in ("images", "sparse_raw", "sparse_up", "sparse/0"):
        (S / d).mkdir(parents=True)
    print(f"Folder: {S}")

    # --- 0. the video ---
    title("0. Video")
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "format=duration,size,bit_rate:stream=width,height,avg_frame_rate", "-of", "json", str(video)],
        capture_output=True, text=True, check=True).stdout)
    st, fm = info["streams"][0], info["format"]
    duration = float(fm["duration"])
    mbit = float(fm.get("bit_rate", 0)) / 1e6
    num, den = (int(x) for x in st["avg_frame_rate"].split("/"))
    video_fps = num / den if den else 0
    expected = int(duration * a.fps)
    print(f"{video.name}: {st['width']}x{st['height']}, {video_fps:.0f} fps, {duration:.1f} s, "
          f"{int(fm['size']) / 1e6:.0f} MB ({mbit:.1f} Mbit/s)")
    print(f"Expected frames with fps={a.fps:g}: ~{expected}")
    bpp = mbit * 1e6 / (int(st["width"]) * int(st["height"]) * max(video_fps, 1))
    if bpp < 0.1:  # WhatsApp ~0.06; phone original ~0.2
        print("WARNING: low bitrate for this resolution, the video looks compressed "
              "(e.g. sent through WhatsApp). Use the phone original.")
    if max(int(st["width"]), int(st["height"])) < 1280:
        print("WARNING: low resolution (long side < 1280 px): the splat will have little detail.")
    if a.fps > video_fps:
        fail(f"fps={a.fps:g} is higher than the video fps ({video_fps:.0f})")
    if not 80 <= expected <= 400:
        print("WARNING: outside the recommended range (150-250 frames). Continuing anyway.")

    # --- 1. frames ---
    title("1. Frame extraction (ffmpeg)")
    L = a.max_side
    times["frames"] = run_cmd(
        ["ffmpeg", "-y", "-i", video, "-vf",
         f"fps={a.fps:g},scale='min({L},iw)':'min({L},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
         "-q:v", "2", S / "images/img_%04d.jpg"], S / "log_frame.txt", "ffmpeg")
    frames = sorted(os.path.basename(f) for f in glob.glob(str(S / "images/*.jpg")))
    if not frames:
        fail("no frames extracted", S / "log_frame.txt")
    from PIL import Image
    w, h = Image.open(S / "images" / frames[0]).size
    print(f"{len(frames)} frames of {w}x{h} ({times['frames']:.0f} s)")

    # --- 2. COLMAP ---
    db = S / "database.db"
    title("2. COLMAP: features")
    times["colmap"] = run_cmd(
        ["colmap", "feature_extractor", "--database_path", db, "--image_path", S / "images",
         "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "OPENCV"],
        S / "log_features.txt", "feature_extractor")
    matcher = "exhaustive_matcher" if len(frames) <= 300 else "sequential_matcher"
    title(f"2. COLMAP: matching ({matcher})")
    times["colmap"] += run_cmd(["colmap", matcher, "--database_path", db], S / "log_matching.txt", matcher)
    title("2. COLMAP: reconstruction (mapper)")
    times["colmap"] += run_cmd(
        ["colmap", "mapper", "--database_path", db, "--image_path", S / "images", "--output_path", S / "sparse_raw"],
        S / "log_mapper.txt", "mapper")
    models = [(m, load_model(m)) for m in sorted(glob.glob(str(S / "sparse_raw/*/")))]
    if not models:
        fail("COLMAP did not create any model", S / "log_mapper.txt")
    for m, sc in models:
        print(f"  model {Path(m).name}: {len(sc.images)} frames")
    M, sc = max(models, key=lambda x: len(x[1].images))
    reg = {i.name for i in sc.images.values()}
    missing = [int(n[4:8]) for n in frames if n not in reg]
    print(f"Chosen model {Path(M).name}: {len(reg)}/{len(frames)} frames registered "
          f"({times['colmap'] / 60:.1f} min)")
    print(f"Missing frames: {ranges(missing)}")
    if len(reg) < 0.8 * len(frames):
        print("WARNING: less than 80% of the frames registered: the splat will have missing or distorted areas.")

    # --- 3. upright scene and (if possible) in meters ---
    title("3. Making the scene upright")
    up = S / "sparse_up"
    run_cmd(["colmap", "model_orientation_aligner", "--image_path", S / "images", "--input_path", M,
             "--output_path", up, "--method", "MANHATTAN-WORLD"], S / "log_orient.txt", "model_orientation_aligner")
    ang = down_angle(up, +1)
    method = "MANHATTAN-WORLD"
    if ang > 10:
        up2 = S / "sparse_up_img"
        up2.mkdir()
        run_cmd(["colmap", "model_orientation_aligner", "--image_path", S / "images", "--input_path", M,
                 "--output_path", up2, "--method", "IMAGE-ORIENTATION"], S / "log_orient_img.txt",
                "model_orientation_aligner (IMAGE-ORIENTATION)")
        ang2 = down_angle(up2, +1)
        print(f"MANHATTAN-WORLD: {ang:.1f}°, IMAGE-ORIENTATION: {ang2:.1f}°")
        if ang2 < ang:
            up, ang, method = up2, ang2, "IMAGE-ORIENTATION"
    print(f"Method {method}, vertical off by {ang:.1f}° (expected < 10°)")

    s = 1.0
    if a.scale:
        title("3. Scale in meters")
        centers = {i.name: i.C() for i in load_model(up).images.values()}
        scales = []
        for ta, tb, meters in a.scale:
            fa, fb = (f"img_{round(float(t) * a.fps) + 1:04d}.jpg" for t in (ta, tb))
            for t, f in ((ta, fa), (tb, fb)):
                if f not in centers:
                    fail(f"the frame at second {t} ({f}) was not registered by COLMAP: "
                         "try a nearby moment when the phone is still")
            d = float(np.linalg.norm(centers[fa] - centers[fb]))
            scales.append(float(meters) / d)
            print(f"  {ta} s ({fa}) <-> {tb} s ({fb}): {d:.4f} units = {float(meters):.3f} m -> scale {scales[-1]:.5f}")
        s = float(np.mean(scales))
        if len(scales) > 1:
            diff = 100 * (max(scales) - min(scales)) / s
            print(f"Difference between the pairs: {diff:.1f}%")
            if diff > 3:
                print("WARNING: the pairs do not agree (> 3%): check times and measurements.")
    (S / "sim3.txt").write_text(f"{s:.8f} 0 1 0 0 0 0 0\n")  # scale + 180° about X: Y up
    run_cmd(["colmap", "model_transformer", "--input_path", up, "--output_path", S / "sparse/0",
             "--transform_path", S / "sim3.txt"], S / "log_transform.txt", "model_transformer")
    print("Scene with Y up" + (", in meters" if a.scale else " (NOT in meters: --scale missing)"))

    # --- 4. training ---
    title(f"4. gsplat training, {a.steps} steps (log: {S / 'log_train.txt'})")
    t = time.time()
    with open(S / "log_train.txt", "w") as f:
        r = subprocess.run(
            [sys.executable, str(TRAIN), "mcmc", "--data-dir", str(S), "--data-factor", "1",
             "--result-dir", str(S / "results"), "--strategy.cap-max", str(a.cap_max),
             "--max-steps", str(a.steps), "--eval-steps", *map(str, curve_steps(a.steps, a.curve_points)),
             "--save-steps", str(a.steps),
             "--ply-steps", str(a.steps), "--no-normalize-world-space", "--save-ply",
             "--disable-video", "--disable-viewer"],
            stdout=f, cwd=ROOT)  # the progress bar (stderr) stays on the terminal
    times["training"] = time.time() - t
    if r.returncode != 0:
        fail("training failed (GPU out of memory? try --cap-max 500000)", S / "log_train.txt")
    ply = S / f"results/ply/point_cloud_{a.steps - 1}.ply"
    if not ply.is_file():
        fail(f"training finished but {ply} is missing", S / "log_train.txt")
    stats_f = S / f"results/stats/val_step{a.steps - 1}.json"
    stats = json.loads(stats_f.read_text()) if stats_f.is_file() else {}

    # --- summary ---
    lines = [
        f"Video:        {video} ({duration:.1f} s, {mbit:.1f} Mbit/s)",
        f"Frames:       {len(frames)} of {w}x{h} (fps={a.fps:g})",
        f"COLMAP:       {len(reg)}/{len(frames)} registered, missing: {ranges(missing)}",
        f"Vertical:     {ang:.1f}° ({method})",
        f"Meters:       {'yes, scale ' + format(s, '.5f') if a.scale else 'no'}",
        f"Training:     {a.steps} steps, {times['training'] / 60:.1f} min",
    ]
    if stats:
        lines.append(f"Quality:      PSNR {stats['psnr']:.1f}, SSIM {stats['ssim']:.3f}, "
                     f"LPIPS {stats['lpips']:.3f}, {stats['num_GS']:,} Gaussians")
    lines += [
        f"Total time:   {(time.time() - t0) / 60:.1f} min",
        f"PLY:          {ply} ({ply.stat().st_size / 1e6:.0f} MB)",
        f"Comparisons:  {S / 'results/renders'} (left real frame, right render)",
        "SuperSplat:   it sets Rotation Z = 180 when loading; set it back to 0, the file already has Y up.",
        f"Diagnostics:  pixi run -e gpu --frozen python tools/diagnostics.py {S.relative_to(ROOT)} --gpu",
    ]
    (S / "summary.txt").write_text("\n".join(lines) + "\n")
    title("Done")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
