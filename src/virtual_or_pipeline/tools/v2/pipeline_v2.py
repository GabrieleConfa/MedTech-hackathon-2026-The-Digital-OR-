"""v2 "processed" pipeline: video -> sharpest frames -> COLMAP -> uniform exposure, weights,
depth -> gsplat with the v2 changes and cleanup -> diagnostics.

Run it with ./pipeline_v2_processed.sh from the project folder:

    ./pipeline_v2_processed.sh VIDEO STEPS FPS [options]
    ./pipeline_v2_processed.sh data/FOLDER STEPS [options]

With a folder (of a previous v1 or v2 run) it reuses frames and COLMAP and redoes
preprocessing, training and cleanup: the quick way to try different parameters. Every run
creates a NEW folder in data/ and never overwrites anything.

All the changes with respect to v1, the parameters and our log of runs: docs/V2_CHANGES.md
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))  # tools/: pipeline.py (v1) for the shared functions
import pipeline as p1  # noqa: E402
import aruco  # noqa: E402
import photometry  # noqa: E402
import depth_maps  # noqa: E402

title, fail, run_cmd = p1.title, p1.fail, p1.run_cmd


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="video, or folder in data/ whose frames and COLMAP to reuse")
    p.add_argument("steps", type=int, help="training steps: 7000 for tests, 15000-30000 for the final version")
    p.add_argument("fps", type=float, nargs="?", help="(video only) frames kept per second: aim for 150-400 frames")
    p.add_argument("--name", help="folder in data/ (default: <source>_v2; if it exists, _2, _3... is appended)")
    g = p.add_argument_group("frames")
    g.add_argument("--max-side", type=int, default=0,
                   help="maximum long side of the frames in px (default 0 = video resolution, 4K included)")
    g.add_argument("--candidates", type=int, default=3,
                   help="candidate frames for every kept frame: the sharpest is kept (default 3)")
    g.add_argument("--min-sharpness", type=float, default=0.0,
                   help="drops kept frames whose sharpness is below this fraction of the median (e.g. 0.3; 0 = keep all)")
    g.add_argument("--duplicate-threshold", type=float, default=1.5,
                   help="drops a frame if it differs from the previous one less than this (0-255, 64 px thumbnail; default 1.5)")
    g = p.add_argument_group("COLMAP")
    g.add_argument("--matcher", choices=["auto", "exhaustive", "sequential"], default="auto",
                   help="auto = exhaustive up to 500 frames, then sequential")
    g.add_argument("--aruco", type=float, metavar="SIDE_CM",
                   help="4×4 ArUco markers in the scene: side of the black square in cm. Scene in meters, floor at Y=0, "
                        "origin on marker --aruco-origin")
    g.add_argument("--aruco-origin", type=int, default=0, help="id of the floor marker used as origin (default 0)")
    g.add_argument("--exclude", nargs="+", metavar="FRAME",
                   help="frames to remove from the COLMAP model (wrong poses), numbers or names: e.g. 85 86 87")
    g = p.add_argument_group("preprocessing")
    g.add_argument("--photometry", choices=["channels", "exposure", "off"], default="channels",
                   help="channels = uniform exposure + white balance (default); exposure = exposure only")
    g.add_argument("--saturation-threshold", type=int, default=250, help="saturated pixels from this value (0-255)")
    g.add_argument("--saturated-weight", type=float, default=0.2,
                   help="loss weight of saturated pixels and their surroundings (1 = like the others, 0 = ignored)")
    g.add_argument("--saturated-dilate", type=float, default=0.01,
                   help="growth of the saturated area, fraction of the long side (default 0.01)")
    g.add_argument("--depth", choices=["large", "base", "small", "off"], default="large",
                   help="Depth Anything V2 model (default large; small is the only one with a commercial license)")
    g.add_argument("--depth-input", type=int, default=518, help="short side of the network input (multiple of 14)")
    g.add_argument("--depth-max-error", type=float, default=0.15,
                   help="drops the depth of an image if it misses the COLMAP points by more than this (median)")
    g.add_argument("--depth-edges", type=float, default=0.05,
                   help="removes the depth where it changes more than this per pixel (object edges)")
    g = p.add_argument_group("training")
    g.add_argument("--cap-max", type=int, default=1_000_000, help="maximum number of Gaussians")
    g.add_argument("--test-every", type=int, default=8, help="one image every N for evaluation (1000 = almost all for training)")
    g.add_argument("--bilateral-grid", action="store_true",
                   help="per-image color correction during training (off: on our tests it cost 5 dB)")
    g.add_argument("--no-random-bkgd", dest="random_bkgd", action="store_false",
                   help="no random background (which penalizes semi-transparent areas)")
    g.add_argument("--depth-lambda", type=float, default=0.05, help="weight of the depth loss (0 = off)")
    g.add_argument("--depth-samples", type=int, default=20_000, help="pixels with depth per image at every step")
    g.add_argument("--sigma-max", type=float, default=0.03,
                   help="maximum radius of the Gaussians, fraction of the scene diagonal (0 = no limit)")
    g.add_argument("--aniso-max", type=float, default=10.0, help="long axis / middle axis maximum (0 = no limit)")
    g.add_argument("--gpu-load", type=float, default=1.0,
                   help="fraction of time the GPU works: 0.6 = less heat, training ~1.7 times longer")
    g.add_argument("--curve-points", type=int, default=15, help="training/evaluation measurements during training")
    g = p.add_argument_group("cleanup (during training)")
    g.add_argument("--cleanup-at", type=float, default=0.85, help="at what fraction of the steps to clean up (0 = never)")
    g.add_argument("--min-opacity", type=float, default=0.005, help="removes the Gaussians less opaque than this")
    g.add_argument("--min-contribution", type=float, default=0.0,
                   help="removes the Gaussians that weigh less than this many pixels in every image (0 = off; try 1)")
    g.add_argument("--empty-margin", type=float, default=0.15,
                   help="'in front of the surface' = closer to the camera by this fraction")
    g.add_argument("--empty-fraction", type=float, default=0.6,
                   help="floater if in front of the surface in this fraction of the images that see it (0 = off)")
    g.add_argument("--bbox-margin", type=float, default=0.05,
                   help="margin around the room, fraction of its size (negative = off)")
    g.add_argument("--protect", type=float, default=0.01,
                   help="opaque Gaussians smaller than this fraction of the scene: never removed as floaters")
    g = p.add_argument_group("other")
    g.add_argument("--stop-after", choices=["frames", "colmap", "pre"], help="stops the pipeline after this step")
    g.add_argument("--no-diagnostics", dest="diagnostics", action="store_false",
                   help="do not run tools/diagnostics.py --gpu at the end")
    return p.parse_args()


def new_folder(base):
    S = ROOT / "data" / base
    k = 2
    while S.exists():
        S = ROOT / "data" / f"{base}_{k}"
        k += 1
    S.mkdir(parents=True)
    return S


def link(src, dst):
    """Hard link (no extra space) or, if not possible, copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ---------------------------------------------------------------------------
# 0-1. Video and sharpest frames
# ---------------------------------------------------------------------------
def video_info(video):
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "format=duration,size,bit_rate:stream=width,height,avg_frame_rate,color_transfer", "-of", "json", str(video)],
        capture_output=True, text=True, check=True).stdout)
    st, fm = info["streams"][0], info["format"]
    num, den = (int(x) for x in st["avg_frame_rate"].split("/"))
    return {"w": int(st["width"]), "h": int(st["height"]), "fps": num / den if den else 0.0,
            "duration": float(fm["duration"]), "mb": int(fm["size"]) / 1e6,
            "mbit": float(fm.get("bit_rate", 0)) / 1e6,
            # HLG (iPhone "HDR"/Dolby Vision, Android HDR) or PQ (HDR10)
            "hdr": st.get("color_transfer") in ("arib-std-b67", "smpte2084")}


# HDR -> SDR with a FIXED curve, the same for all frames: no per-frame peak detection and no
# Dolby Vision dynamic metadata, which would change the look like automatic exposure does.
# libplacebo runs on the GPU through Vulkan.
HDR_START = ["-init_hw_device", "vulkan"]
HDR_FILTER = ("libplacebo=tonemapping=bt.2390:peak_detect=0:apply_dolbyvision=0:colorspace=bt709:"
              "color_primaries=bt709:color_trc=bt709:range=pc:format=yuv444p,"
              "scale=in_color_matrix=bt709:in_range=pc:out_range=pc")


def sharpness(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = 1024 / max(g.shape)
    if s < 1:
        g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def thumbnail(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, max(1, round(64 * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32)


def extract_frames(video, S, fps, candidates, max_side, dup_threshold, hdr=False, min_sharpness=0.0):
    """Decodes at fps·candidates, keeps the sharpest frame of every group, skips duplicates."""
    out = S / "images_raw"
    out.mkdir()
    vf = f"fps={fps * candidates:g}" + ("," + HDR_FILTER if hdr else "")
    start = HDR_START if hdr else []
    if max_side:
        L = max_side
        vf += f",scale='min({L},iw)':'min({L},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
    test = subprocess.run(["ffmpeg", "-v", "error", *start, "-i", str(video), "-vf", vf, "-frames:v", "1",
                           "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
    img = cv2.imdecode(np.frombuffer(test.stdout, np.uint8), cv2.IMREAD_COLOR) if test.stdout else None
    if img is None:
        fail("ffmpeg cannot read the video:\n" + test.stderr.decode(errors="replace")[-1500:])
    H, W = img.shape[:2]
    with open(S / "log_frame.txt", "w") as log:
        proc = subprocess.Popen(["ffmpeg", "-v", "error", *start, "-i", str(video), "-vf", vf, "-f", "rawvideo",
                                 "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=log)
        rows, group, prev, k, i = [], [], None, 0, 0

        def close_group():
            nonlocal prev, k
            sh, j, fr = max(group, key=lambda x: x[0])
            mean = float(np.mean([x[0] for x in group]))
            mini = thumbnail(fr)
            second = j / (fps * candidates)
            if prev is not None and float(np.abs(mini - prev).mean()) < dup_threshold:
                rows.append(["", f"{second:.2f}", f"{sh:.1f}", f"{mean:.1f}", "duplicate"])
                return
            k += 1
            name = f"img_{k:04d}.jpg"
            cv2.imwrite(str(out / name), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append([name, f"{second:.2f}", f"{sh:.1f}", f"{mean:.1f}", "kept"])
            prev = mini

        n = W * H * 3
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            group.append((sharpness(fr), i, fr))
            i += 1
            if len(group) == candidates:
                close_group()
                group = []
        if group:
            close_group()
        proc.wait()
    if proc.returncode != 0:
        fail("ffmpeg failed", S / "log_frame.txt")
    blurry = 0
    if min_sharpness > 0:  # frames that are too blurry: removed, then renumbered
        kept = [r for r in rows if r[-1] == "kept"]
        threshold = min_sharpness * float(np.median([float(r[2]) for r in kept]))
        k = 0
        for r in kept:
            old = out / r[0]
            if float(r[2]) < threshold:
                old.unlink()
                r[-1], r[0] = "blurry", ""
                blurry += 1
            else:
                k += 1
                new = f"img_{k:04d}.jpg"
                if new != r[0]:
                    old.rename(out / new)
                    r[0] = new
    with open(S / "selected_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "second", "sharpness", "group_mean_sharpness", "outcome"])
        w.writerows(rows)
    duplicates = sum(r[-1] == "duplicate" for r in rows)
    gain = [float(r[2]) / float(r[3]) for r in rows if r[-1] == "kept" and float(r[3]) > 0]
    return {"candidates": i, "kept": k, "duplicates": duplicates, "blurry": blurry, "w": W, "h": H,
            "sharpness_gain": float(np.median(gain)) if gain else 1.0}


# ---------------------------------------------------------------------------
# 2-3. COLMAP and upright scene (as in v1, but on the frames in images_raw/)
# ---------------------------------------------------------------------------
def colmap(S, n_frames, matcher):
    raw = S / "images_raw"
    db = S / "database.db"
    t = run_cmd(["colmap", "feature_extractor", "--database_path", db, "--image_path", raw,
                 "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "OPENCV"],
                S / "log_features.txt", "feature_extractor")
    if matcher == "auto":
        matcher = "exhaustive" if n_frames <= 500 else "sequential"
    print(f"  matching: {matcher}_matcher", flush=True)
    t += run_cmd(["colmap", f"{matcher}_matcher", "--database_path", db], S / "log_matching.txt", matcher)
    (S / "sparse_raw").mkdir()
    t += run_cmd(["colmap", "mapper", "--database_path", db, "--image_path", raw, "--output_path", S / "sparse_raw"],
                 S / "log_mapper.txt", "mapper")
    models = [(m, p1.load_model(m)) for m in sorted(str(d) for d in (S / "sparse_raw").iterdir() if d.is_dir())]
    if not models:
        fail("COLMAP did not create any model", S / "log_mapper.txt")
    for m, sc in models:
        print(f"  model {Path(m).name}: {len(sc.images)} frames")
    M, sc = max(models, key=lambda x: len(x[1].images))
    reg = {i.name for i in sc.images.values()}
    frames = sorted(p.name for p in raw.iterdir())
    missing = [int(n[4:8]) for n in frames if n not in reg]
    print(f"Chosen model {Path(M).name}: {len(reg)}/{len(frames)} frames registered ({t / 60:.1f} min)")
    print(f"Missing frames: {p1.ranges(missing)}")
    if len(reg) < 0.8 * len(frames):
        print("WARNING: less than 80% of the frames registered: the splat will have missing or distorted areas.")
    return Path(M), len(reg), len(frames), missing, t


def make_upright(S, M):
    raw = S / "images_raw"
    up = S / "sparse_up"
    up.mkdir()
    run_cmd(["colmap", "model_orientation_aligner", "--image_path", raw, "--input_path", M,
             "--output_path", up, "--method", "MANHATTAN-WORLD"], S / "log_orient.txt", "model_orientation_aligner")
    ang, method = p1.down_angle(up, +1), "MANHATTAN-WORLD"
    if ang > 10:
        up2 = S / "sparse_up_img"
        up2.mkdir()
        run_cmd(["colmap", "model_orientation_aligner", "--image_path", raw, "--input_path", M,
                 "--output_path", up2, "--method", "IMAGE-ORIENTATION"], S / "log_orient_img.txt",
                "model_orientation_aligner (IMAGE-ORIENTATION)")
        ang2 = p1.down_angle(up2, +1)
        print(f"MANHATTAN-WORLD: {ang:.1f}°, IMAGE-ORIENTATION: {ang2:.1f}°")
        if ang2 < ang:
            up, ang, method = up2, ang2, "IMAGE-ORIENTATION"
    # scale 1 (meters only with --aruco) + 180° about X: Y up
    (S / "sim3.txt").write_text("1 0 1 0 0 0 0 0\n")
    (S / "sparse/0").mkdir(parents=True)
    run_cmd(["colmap", "model_transformer", "--input_path", up, "--output_path", S / "sparse/0",
             "--transform_path", S / "sim3.txt"], S / "log_transform.txt", "model_transformer")
    print(f"Method {method}, vertical off by {ang:.1f}° (expected < 10°)")
    return ang, method


def from_folder(src, S):
    """Reuses frames and COLMAP of a previous run (v1: images/; v2: images_raw/)."""
    raw_src = src / "images_raw" if (src / "images_raw").is_dir() else src / "images"
    if not (src / "sparse/0/images.bin").is_file():
        fail(f"{src} has no sparse/0/images.bin: a run with finished COLMAP is needed")
    for p in sorted(raw_src.iterdir()):
        if p.is_file():
            link(p, S / "images_raw" / p.name)
    for d in ("sparse/0", "sparse_raw", "sparse_up", "sparse_up_img"):
        if (src / d).is_dir():
            shutil.copytree(src / d, S / d)
    for f in ["database.db", "sim3.txt", "sim3_upright.txt", "aruco.json", "aruco.txt", "selected_frames.csv",
              *(p.name for p in src.glob("log_*.txt"))]:
        if (src / f).is_file() and not f.startswith(("log_train", "log_depth", "log_diagnostics")):
            shutil.copy2(src / f, S / f)
    reg = len(p1.load_model(S / "sparse/0").images)
    n = sum(1 for _ in (S / "images_raw").iterdir())
    print(f"Reused from {src}: {n} frames ({raw_src.name}/), {reg} registered, COLMAP in sparse/0")
    return reg, n


def read_sim3(f):
    v = [float(x) for x in Path(f).read_text().split()]
    from scipy.spatial.transform import Rotation
    return v[0], Rotation.from_quat([v[2], v[3], v[4], v[1]]).as_matrix(), np.array(v[5:8])


def write_sim3(f, s, R, t):
    qw, qx, qy, qz = aruco.quaternion(R)
    Path(f).write_text(f"{s:.10f} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} {t[0]:.10f} {t[1]:.10f} {t[2]:.10f}\n")


def aruco_step(S, side_cm, origin):
    """Scene in meters from the markers: transforms sparse/0 (the previous model stays in sparse_before_aruco/)."""
    r = aruco.compute(S, side_cm / 100, origin)
    (S / "aruco.json").write_text(json.dumps(r, indent=1))
    (S / "aruco.txt").write_text(aruco.report(r) + "\n")
    print(aruco.report(r))
    s2, R2, t2 = r["scale"], np.array(r["R"]), np.array(r["t"])
    before = {i.name: i.C() for i in p1.load_model(S / "sparse/0").images.values()}
    write_sim3(S / "sim3_aruco.txt", s2, R2, t2)
    shutil.move(S / "sparse/0", S / "sparse_before_aruco")
    (S / "sparse/0").mkdir()
    run_cmd(["colmap", "model_transformer", "--input_path", S / "sparse_before_aruco", "--output_path", S / "sparse/0",
             "--transform_path", S / "sim3_aruco.txt"], S / "log_aruco.txt", "model_transformer (ArUco)")
    after = {i.name: i.C() for i in p1.load_model(S / "sparse/0").images.values()}
    offset = max(np.linalg.norm(after[n] - (s2 * R2 @ c + t2)) for n, c in before.items() if n in after)
    if offset > 1e-3:
        fail(f"the ArUco transform does not match (offset {offset:.4f} m): check sim3_aruco.txt")
    # sim3.txt = full transform from sparse_up to sparse/0 (the diagnostics read it to know whether it is in meters)
    if (S / "sim3.txt").is_file():
        s1, R1, t1 = read_sim3(S / "sim3.txt")
        shutil.copy2(S / "sim3.txt", S / "sim3_upright.txt")
        write_sim3(S / "sim3.txt", s2 * s1, R2 @ R1, s2 * R2 @ t1 + t2)
    return r


def exclude(S, frames):
    """Removes the frames with wrong poses from the COLMAP model (sparse/0), with colmap image_deleter.
    The full model stays in sparse_with_excluded/."""
    names = sorted({f"img_{int(f):04d}.jpg" if f.isdigit() else (f if f.endswith(".jpg") else f + ".jpg")
                    for f in frames})
    before = p1.load_model(S / "sparse/0")
    present = {i.name for i in before.images.values()}
    absent = [n for n in names if n not in present]
    if absent:
        fail(f"--exclude: not in the COLMAP model: {', '.join(absent)}")
    (S / "excluded.txt").write_text("\n".join(names) + "\n")
    shutil.move(S / "sparse/0", S / "sparse_with_excluded")
    (S / "sparse/0").mkdir()
    run_cmd(["colmap", "image_deleter", "--input_path", S / "sparse_with_excluded", "--output_path", S / "sparse/0",
             "--image_names_path", S / "excluded.txt"], S / "log_exclude.txt", "image_deleter")
    after = p1.load_model(S / "sparse/0")
    print(f"Removed from the model: {', '.join(names)} -> {len(after.images)} frames registered "
          f"(full model in sparse_with_excluded/)")
    return len(after.images)


GPU_FIELDS = ("timestamp,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used,"
              "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown")


def gpu_monitor(S):
    """GPU temperature, power and slowdowns every 5 s in log_gpu.csv, while training runs."""
    try:
        return subprocess.Popen(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,nounits", "-l", "5"],
                                stdout=open(S / "log_gpu.csv", "w"), stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        return None


def gpu_summary(S):
    f = S / "log_gpu.csv"
    if not f.is_file():
        return ""
    rows = [r for r in csv.reader(open(f)) if r and not r[0].startswith("timestamp")]
    num = lambda x: float(x) if x.strip().replace(".", "", 1).isdigit() else float("nan")
    temp = [num(r[1]) for r in rows]
    power = [num(r[2]) for r in rows]
    thermal = sum(len(r) > 7 and "Active" in (r[6].strip(), r[7].strip()) for r in rows)
    if not temp:
        return ""
    return (f"max temperature {np.nanmax(temp):.0f} °C (mean {np.nanmean(temp):.0f}), max power {np.nanmax(power):.0f} W "
            f"(mean {np.nanmean(power):.0f}), thermal slowdowns: "
            + (f"{thermal} samples out of {len(rows)}" if thermal else "none") + "  [log_gpu.csv]")


def reuse_depth(src, S, a):
    """If the source has depth maps computed with the same parameters, links them."""
    f = src / "depth" / "params.json"
    if not f.is_file():
        return False
    par = json.loads(f.read_text())
    wanted = {"model": a.depth, "input": a.depth_input, "max_error": a.depth_max_error,
              "edge_threshold": a.depth_edges}
    if any(par.get(k) != v for k, v in wanted.items()):
        return False
    if "centers" in par:  # same poses (scale, axes)? otherwise the depth maps are in another scale
        now = {i.name: i.C() for i in p1.load_model(S / "sparse/0").images.values()}
        common = [n for n in par["centers"] if n in now]
        if not common or max(np.linalg.norm(np.array(par["centers"][n]) - now[n]) for n in common) > 1e-4:
            print("the source depth maps are in another scale or have other poses: computing them again")
            return False
    for p in (src / "depth").iterdir():
        link(p, S / "depth" / p.name)
    return True


def depth_summary(S):
    rows = list(csv.DictReader(open(S / "depth" / "alignment.csv")))
    err = [float(r["median_rel_error"]) for r in rows if r["median_rel_error"]]
    valid = sum(r["valid"] == "yes" for r in rows)
    return (f"valid depth for {valid}/{len(rows)} images"
            + (f", median relative error on the COLMAP points {100 * np.median(err):.1f}% "
               f"(worst {100 * max(err):.1f}%)" if err else ""))


# ---------------------------------------------------------------------------
def main():
    a = parse()
    t0 = time.time()
    times = {}
    source = Path(a.source).resolve()
    if not source.exists():
        fail(f"not found: {source}")
    is_folder = source.is_dir()
    if not is_folder and a.fps is None:
        fail("a video also needs FPS (frames kept per second), e.g. 3")
    if not (ROOT / "third_party/gsplat/examples/simple_trainer.py").is_file():
        fail("the gsplat scripts are missing. Run ./setup.sh, or:\n  git clone --depth 1 --branch v1.5.3 "
             "https://github.com/nerfstudio-project/gsplat.git third_party/gsplat")
    if a.depth != "off" and not (is_folder and (source / "depth/params.json").is_file()):
        ok, msg = depth_maps.available(a.depth)
        if not ok:
            fail(msg)

    S = new_folder(a.name or f"{source.name if is_folder else source.stem}_v2")
    print(f"Folder: {S}")
    summ = [f"Pipeline:     v2 processed ({' '.join(sys.argv[1:])})"]

    if is_folder:
        title("1-3. Frames and COLMAP reused")
        reg, n_frames = from_folder(source, S)
        summ += [f"Source:       {source} (frames and COLMAP reused)", f"Frames:       {reg}/{n_frames} registered"]
    else:
        title("0. Video")
        v = video_info(source)
        print(f"{source.name}: {v['w']}x{v['h']}, {v['fps']:.0f} fps, {v['duration']:.1f} s, "
              f"{v['mb']:.0f} MB ({v['mbit']:.1f} Mbit/s)")
        if v["hdr"]:
            print("HDR video (e.g. iPhone Dolby Vision): converted to SDR with a fixed curve for all frames. "
                  "Next time, better to record without HDR.")
        if v["mbit"] * 1e6 / (v["w"] * v["h"] * max(v["fps"], 1)) < 0.1:
            print("WARNING: low bitrate, the video looks compressed (e.g. sent through WhatsApp). Use the original.")
        cand = a.candidates
        if a.fps * cand > v["fps"]:
            cand = max(1, int(v["fps"] // a.fps))
            print(f"fps × candidates is above the video fps: candidates reduced to {cand}")
        if a.fps > v["fps"]:
            fail(f"fps={a.fps:g} is higher than the video fps ({v['fps']:.0f})")
        expected = int(v["duration"] * a.fps)
        print(f"Expected frames: ~{expected} (each the sharpest of {cand})")
        if not 80 <= expected <= 500:
            print("WARNING: outside the recommended range (150-400 frames). Continuing anyway.")

        title("1. Sharpest frames")
        t = time.time()
        fr = extract_frames(source, S, a.fps, cand, a.max_side, a.duplicate_threshold, v["hdr"], a.min_sharpness)
        times["frames"] = time.time() - t
        print(f"{fr['kept']} frames of {fr['w']}x{fr['h']} out of {fr['candidates']} candidates, "
              f"{fr['duplicates']} duplicates and {fr['blurry']} blurry dropped; sharpness of the chosen frame / group mean: "
              f"{fr['sharpness_gain']:.2f}× ({times['frames']:.0f} s)")
        if fr["kept"] == 0:
            fail("no frames extracted", S / "log_frame.txt")
        summ += [f"Video:        {source} ({v['w']}x{v['h']}, {v['duration']:.1f} s, {v['mbit']:.1f} Mbit/s)",
                 f"Frames:       {fr['kept']} of {fr['w']}x{fr['h']} (fps={a.fps:g}, the sharpest of {cand}, "
                 f"{fr['duplicates']} duplicates dropped)"]
        if a.stop_after == "frames":
            print(f"\nStopped after the frames: {S / 'images_raw'}")
            return

        title("2. COLMAP")
        M, reg, n_frames, missing, times["colmap"] = colmap(S, fr["kept"], a.matcher)
        title("3. Making the scene upright (Y up)")
        ang, method = make_upright(S, M)
        summ += [f"COLMAP:       {reg}/{n_frames} registered, missing: {p1.ranges(missing)}",
                 f"Vertical:     {ang:.1f}° ({method})"]
        if a.stop_after == "colmap":
            print(f"\nStopped after COLMAP: {S / 'sparse/0'}")
            return

    if a.aruco:
        title(f"3a. ArUco markers (side {a.aruco:g} cm): scene in meters")
        if (S / "aruco.json").is_file():
            print("already in meters: the source had aruco.json (see aruco.txt)")
        else:
            r = aruco_step(S, a.aruco, a.aruco_origin)
            summ.append(f"ArUco:        {len(r['markers'])} markers, scale {r['scale']:.5f}, reconstructed sides ±"
                        f"{r['side_spread_pct']:.1f}%, floor {r['floor']}, origin marker "
                        f"{r['origin_marker']} (aruco.txt)")

    if a.exclude:
        title("3b. Excluded frames")
        reg = exclude(S, a.exclude)
        summ.append(f"Excluded:     {' '.join(a.exclude)} ({reg} frames left in the model)")

    title("4a. Uniform exposure and weights of saturated pixels")
    t = time.time()
    r = photometry.run(S, a.photometry, a.saturation_threshold, a.saturated_weight, a.saturated_dilate)
    times["photometry"] = time.time() - t
    print("\n".join(photometry.summary(r)) + f"  ({times['photometry']:.0f} s)")
    summ.append(f"Photometry:   {a.photometry}: from {r['stop_min']:+.2f} to {r['stop_max']:+.2f} stops, "
                f"{r['images_with_weights']} images with saturated pixels (weight {a.saturated_weight:g})")

    has_depth = False
    if a.depth != "off":
        title(f"4b. Depth (Depth Anything V2 {a.depth})")
        t = time.time()
        if is_folder and reuse_depth(source, S, a):
            print(f"reused from {source / 'depth'} (same parameters)")
        else:
            ok, msg = depth_maps.available(a.depth)
            if not ok:
                fail(msg)
            with open(S / "log_depth.txt", "w") as f:  # separate process: frees the GPU for training
                rr = subprocess.run([sys.executable, str(HERE / "depth_maps.py"), str(S), "--model", a.depth,
                                     "--input", str(a.depth_input), "--max-error", str(a.depth_max_error),
                                     "--edge-threshold", str(a.depth_edges)], stdout=f, stderr=subprocess.STDOUT)
            if rr.returncode != 0:
                fail("depth estimation failed", S / "log_depth.txt")
        times["depth"] = time.time() - t
        rd = depth_summary(S)
        print(f"{rd} ({times['depth']:.0f} s)")
        summ.append(f"Depth:        {a.depth}, {rd}")
        has_depth = any((S / "depth").glob("*.npy"))
    if a.stop_after == "pre":
        print(f"\nStopped after preprocessing: {S}")
        return

    title(f"5. gsplat v2 training, {a.steps} steps (log: {S / 'log_train.txt'})")
    cmd = [sys.executable, str(HERE / "train_v2.py"), "mcmc", "--data-dir", str(S), "--data-factor", "1",
           "--result-dir", str(S / "results"), "--strategy.cap-max", str(a.cap_max), "--max-steps", str(a.steps),
           "--eval-steps", *map(str, p1.curve_steps(a.steps, a.curve_points)), "--save-steps", str(a.steps),
           "--ply-steps", str(a.steps), "--test-every", str(a.test_every), "--no-normalize-world-space",
           "--save-ply", "--disable-video", "--disable-viewer",
           "--use-bilateral-grid" if a.bilateral_grid else "--no-use-bilateral-grid",
           "--random-bkgd" if a.random_bkgd else "--no-random-bkgd",
           "--weights-dir", "weights", "--depth-dir", "depth" if has_depth else "",
           "--depth-samples", str(a.depth_samples),
           "--sigma-max", str(a.sigma_max), "--aniso-max", str(a.aniso_max),
           "--cleanup-at", str(a.cleanup_at), "--min-opacity", str(a.min_opacity),
           "--min-contribution", str(a.min_contribution), "--empty-margin", str(a.empty_margin),
           "--empty-fraction", str(a.empty_fraction), "--bbox-margin", str(a.bbox_margin), "--protect", str(a.protect),
           "--gpu-load", str(a.gpu_load)]
    cmd += ["--depth-loss", "--depth-lambda", str(a.depth_lambda)] if a.depth_lambda > 0 else ["--no-depth-loss"]
    t = time.time()
    gpu = gpu_monitor(S)
    with open(S / "log_train.txt", "w") as f:
        rr = subprocess.run(cmd, stdout=f, cwd=ROOT)  # the progress bar (stderr) stays on the terminal
    times["training"] = time.time() - t
    if gpu:
        gpu.terminate()
    rg = gpu_summary(S)
    if rg:
        print(rg)
        summ.append("GPU:          " + rg)
    if rr.returncode != 0:
        fail("training failed (GPU out of memory? try --cap-max 500000 or --max-side 1920)",
             S / "log_train.txt")
    ply = S / f"results/ply/point_cloud_{a.steps - 1}.ply"
    if not ply.is_file():
        fail(f"training finished but {ply} is missing", S / "log_train.txt")
    stats_f = S / f"results/stats/val_step{a.steps - 1}.json"
    stats = json.loads(stats_f.read_text()) if stats_f.is_file() else {}
    cl_f = S / "results/stats/cleanup.json"
    cl = json.loads(cl_f.read_text()) if cl_f.is_file() else None
    summ.append(f"Training:     {a.steps} steps, {times['training'] / 60:.1f} min")
    if stats:
        cc = f" (with color correction {stats['cc_psnr']:.1f})" if "cc_psnr" in stats else ""
        summ.append(f"Quality:      PSNR {stats['psnr']:.1f}{cc}, SSIM {stats['ssim']:.3f}, LPIPS {stats['lpips']:.3f}, "
                    f"{stats['num_GS']:,} Gaussians")
    if cl:
        summ.append(f"Cleanup:      step {cl['step']}: " + " ".join(
            f"{k} {v:,}" for k, v in cl.items() if k in ("opacity", "contribution", "bbox", "empty"))
            + f" -> removed {cl['total']:,} out of {cl['before']:,}")

    if a.diagnostics:
        title("6. Diagnostics (tools/diagnostics.py --gpu)")
        t = time.time()
        with open(S / "log_diagnostics.txt", "w") as f:
            rr = subprocess.run([sys.executable, str(ROOT / "tools/diagnostics.py"), str(S), "--gpu"],
                                stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        times["diagnostics"] = time.time() - t
        rep = S / "diagnostics/report.txt"
        if rr.returncode == 0 and rep.is_file():
            text = rep.read_text()
            print(text[text.find("PROBLEMS FOUND"):] if "PROBLEMS FOUND" in text else "no problems found")
        else:
            print(f"diagnostics failed: see {S / 'log_diagnostics.txt'}")

    summ += [
        f"Total time:   {(time.time() - t0) / 60:.1f} min",
        f"PLY:          {ply} ({ply.stat().st_size / 1e6:.0f} MB)",
        f"360° turn:    {S / 'results/renders'}/turn360_before_cleanup.jpg and turn360_final.jpg",
        f"Comparisons:  {S / 'results/renders'} (left real frame, right render)",
        f"Diagnostics:  {S / 'diagnostics/report.txt'}",
        "SuperSplat:   it sets Rotation Z = 180 when loading; set it back to 0, the file already has Y up.",
        "Run log:      add a row to docs/V2_CHANGES.md (all parameters in params_v2.json)",
    ]
    (S / "summary.txt").write_text("\n".join(summ) + "\n")
    (S / "params_v2.json").write_text(json.dumps({**vars(a), "times_s": {k: round(v) for k, v in times.items()}},
                                                 indent=1, ensure_ascii=False))
    title("Done")
    print("\n".join(summ))


if __name__ == "__main__":
    main()
