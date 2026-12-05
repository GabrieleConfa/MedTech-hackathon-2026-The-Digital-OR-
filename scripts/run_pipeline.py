"""One command from a room video to the Unity scene: video + prompts -> cleaned splat + highlights.

What:  runs every stage of the Digital OR pipeline in order and writes one run folder:
         1. reconstruction (teammate pipeline, src/virtual_or_pipeline, Linux + NVIDIA GPU):
            sharpest frames -> COLMAP -> upright scene -> ArUco metric scale (optional) ->
            uniform exposure + depth maps -> gsplat MCMC training with in-training cleanup.
            On Windows it runs inside WSL2 (backend "wsl"); on Linux directly ("local").
         2. copy back: training images, COLMAP model, PLY and reports into the run folder.
         3. cleanup: delete-only "gentle" cleanup (tools/splat_cleanup/clean_cpu.py): NaN,
            near-invisible Gaussians, outliers, tiny stray clusters; kept rows bit-identical.
         4. segmentation: SAM 3 finds every prompt of the .txt in the training frames
            (src/segmentation/segment_frames.py) and the masks are lifted onto the Gaussians of
            the cleaned splat (label_splats.py).
         5. highlights: one Unity highlight set for all prompts (export_highlights.py).
         6. result.json: paths of the PLY and the highlight set, metric or not, objects found.
Why:   the Unity start menu (drag and drop a video, type "robotic arm, white box") calls this
       script and loads the PLY when it is done. It also runs on its own from a terminal.
How it connects:
       * Unity reads stdout: lines "@@PROGRESS {json}" (stage changes), "@@RESULT {json}" (done)
         and "@@ERROR {json}" (failed); every other line is log text. The same lines go to
         <run>/pipeline.log.
       * Cancel: create the file <run>/CANCEL; the running stage is stopped (in WSL too).
       * Paths in <run>/result.json are relative to the repo root (absolute only for folders
         outside it), so runs can be copied to another machine; the @@RESULT line carries
         the same result with absolute paths for the process that is waiting for it.
       * Run names (--name or the default <video>_<date_time>) keep only letters, digits, _
         and -; a name whose reconstruction folder already exists is refused.
       This is a demo pipeline, not a validated measurement or safety system.

Prompts file (.txt): objects separated by commas or new lines, e.g. "robotic arm, white box".
An optional "=score" sets that prompt's SAM 3 detection threshold (default --sam-score), e.g.
"surgical table=0.3" (the CT couch needs a lower threshold than the default 0.5).

Usage (from the repo root; on Windows the project venv's python):
  python scripts/run_pipeline.py --video room.mov --prompts objects.txt --aruco 15
  python scripts/run_pipeline.py --video room.mov --prompts objects.txt --dry-run
  python scripts/run_pipeline.py --from-dataset data/sala_final_v1 --prompts objects.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path, PureWindowsPath

REPO = Path(__file__).resolve().parents[1]
PIPELINE_DIR = REPO / "src" / "virtual_or_pipeline"
SEG = REPO / "src" / "segmentation"
CLEAN = REPO / "tools" / "splat_cleanup" / "clean_cpu.py"
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
STAGES = ["reconstruction", "copy", "cleanup", "segmentation", "highlights", "done"]
DEFAULT_SCORE = 0.5
LINE_END = re.compile(rb"\r\n|\r|\n")   # \r\n = Windows line end; a bare \r = progress-bar redraw


class PipelineError(RuntimeError):
    """A stage failed; the message says which and where the log is."""


class Cancelled(RuntimeError):
    """The CANCEL file appeared."""


# ------------------------------------------------------------------ output protocol -----------

class Reporter:
    """Prints log lines and protocol lines to stdout and to <run>/pipeline.log."""

    def __init__(self):
        self.log_file = None
        self.lock = threading.Lock()

    def open(self, path: Path):
        # Kept open for the whole run (closed at exit); a with-block would close it after one line.
        self.log_file = open(path, "a", encoding="utf-8")  # noqa: SIM115

    def line(self, text: str):
        with self.lock:
            print(text, flush=True)
            if self.log_file:
                self.log_file.write(text + "\n")
                self.log_file.flush()

    def event(self, kind: str, **data):
        self.line(f"@@{kind} " + json.dumps(data, ensure_ascii=False))

    def stage(self, name: str, message: str):
        self.event("PROGRESS", stage=name, index=STAGES.index(name), total=len(STAGES) - 1,
                   message=message)


R = Reporter()


# ------------------------------------------------------------------ inputs --------------------

def parse_prompts(text: str, default_score: float) -> list[dict]:
    """'robotic arm, white box\\nsurgical table=0.3' -> [{prompt, id, score}, ...] (unique ids)."""
    items, seen = [], set()
    for raw in re.split(r"[,\n;]+", text):
        part = raw.strip()
        if not part or part.startswith("#"):
            continue
        score = default_score
        if "=" in part:
            part, _, value = part.rpartition("=")
            part = part.strip()
            try:
                score = float(value)
            except ValueError as exc:
                raise PipelineError(f"prompt '{raw.strip()}': '{value}' is not a number") from exc
            if not 0.0 < score < 1.0:
                raise PipelineError(f"prompt '{raw.strip()}': score must be between 0 and 1")
        object_id = re.sub(r"[^a-z0-9]+", "_", part.lower()).strip("_")[:40]
        if not object_id or object_id in seen:
            continue
        seen.add(object_id)
        items.append({"prompt": part, "id": object_id, "score": score})
    return items


def to_wsl_path(path: Path | str) -> str:
    """C:\\a\\b -> /mnt/c/a/b (default WSL automount). POSIX paths are returned unchanged."""
    text = str(path)
    if text.startswith("/"):
        return text
    p = PureWindowsPath(text)
    if not p.drive or not p.drive.endswith(":"):
        raise PipelineError(f"cannot convert '{text}' to a WSL path (needs a drive letter)")
    return "/mnt/" + p.drive[0].lower() + "/" + "/".join(p.parts[1:])


def safe_name(text: str) -> str:
    """A run name that is safe as one folder name here AND inside WSL: letters, digits, _ and -.

    The name becomes <out>/<name> and the teammate pipeline's data/<name>, and is used in a
    pkill pattern on cancel, so separators, '..', spaces and shell characters are replaced.
    """
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_") or "run"


def run_name(video: Path | None, dataset: Path | None) -> str:
    """Default run name: <video or dataset name>_<date>_<time>, unique per second."""
    stem = (video.stem if video else dataset.name) if (video or dataset) else "run"
    return f"{safe_name(stem)}_{datetime.now():%Y%m%d_%H%M%S}"


def portable(path: Path | str) -> str:
    """Path relative to the repo root (forward slashes) when it lies inside it, else unchanged.

    result.json stays valid when the repo, or just outputs/, is copied to another machine: the
    Unity start menu resolves relative paths against the base folder, then the run folder.
    """
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:      # outside the repo (e.g. --out elsewhere): only the absolute path works
        return str(p)


# ------------------------------------------------------------------ process helpers -----------

def check_cancel(run_dir: Path):
    if (run_dir / "CANCEL").exists():
        raise Cancelled("cancelled by the user")


def run_streamed(cmd: list[str], run_dir: Path, label: str, on_cancel=None, cwd=None, env=None):
    """Runs cmd, forwards its output line by line (progress bars with \\r are throttled), and
    stops it when <run>/CANCEL appears. Raises PipelineError on a non-zero exit."""
    R.line(f"[{label}] $ " + " ".join(shlex.quote(str(c)) for c in cmd))
    # Unbuffered children: their lines arrive while they run, not all at once at the end.
    child_env = dict(env or os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            cwd=cwd, env=child_env)

    def emit(piece: bytes, redraw: bool, state: dict):
        text = piece.decode("utf-8", errors="replace").rstrip()
        if not text:
            return
        if redraw:                      # progress bar redraw (bare \r): one line every 2 s at most
            now = time.monotonic()
            if now - state["last_redraw"] < 2.0:
                return
            state["last_redraw"] = now
        R.line(f"[{label}] {text}")

    def pump():
        buf, state = b"", {"last_redraw": 0.0}
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            eof = not chunk
            buf += chunk
            while True:
                m = LINE_END.search(buf)
                if not m:
                    break
                # A \r at the very end may be the first half of \r\n: wait for the next chunk.
                if m.group() == b"\r" and m.end() == len(buf) and not eof:
                    break
                emit(buf[:m.start()], m.group() == b"\r", state)
                buf = buf[m.end():]
            if eof:
                break
        emit(buf, False, state)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        while proc.poll() is None:
            if (run_dir / "CANCEL").exists():
                R.line(f"[{label}] cancel requested: stopping")
                if on_cancel:
                    on_cancel()
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise Cancelled("cancelled by the user")
            time.sleep(0.5)
    finally:
        reader.join(timeout=30)   # the rest of the output (a WSL child may hold the pipe a moment)
    if proc.returncode != 0:
        raise PipelineError(f"{label} failed (exit code {proc.returncode}); see {run_dir / 'pipeline.log'}")


# ------------------------------------------------------------------ 1. reconstruction ---------

def reconstruction_command(args, name: str) -> tuple[list[str], str]:
    """The teammate pipeline call (operating-room recipe from its requirements.txt), and the
    data folder it will write, as a path of the machine that runs it."""
    backend = args.backend
    pipe_dir = args.wsl_pipeline_dir if backend == "wsl" and args.wsl_pipeline_dir else (
        to_wsl_path(PIPELINE_DIR) if backend == "wsl" else str(PIPELINE_DIR))
    video = to_wsl_path(args.video.resolve()) if backend == "wsl" else str(args.video.resolve())
    pipe_args = [video, str(args.steps), args.fps_value, "--name", name,
                 "--max-side", str(args.max_side), "--candidates", str(args.candidates),
                 "--min-sharpness", str(args.min_sharpness),
                 "--saturated-weight", str(args.saturated_weight), "--cap-max", str(args.cap_max),
                 "--depth", args.depth, "--gpu-load", str(args.gpu_load)]
    if args.aruco:
        pipe_args += ["--aruco", f"{args.aruco:g}"]
    data_dir = f"{pipe_dir}/data/{name}"
    if backend == "local":
        return ["bash", str(PIPELINE_DIR / "pipeline_v2_processed.sh"), *pipe_args], data_dir
    # wsl: pixi is installed in ~/.pixi/bin, which a non-interactive shell does not have on PATH.
    script = (f'export PATH="$HOME/.pixi/bin:$PATH"; cd {shlex.quote(pipe_dir)} && '
              f"bash ./pipeline_v2_processed.sh " + " ".join(shlex.quote(a) for a in pipe_args))
    wsl = ["wsl.exe"] + (["-d", args.wsl_distro] if args.wsl_distro else []) + ["-e", "bash", "-lc", script]
    return wsl, data_dir


def wsl_prefix(args) -> list[str]:
    return ["wsl.exe"] + (["-d", args.wsl_distro] if args.wsl_distro else []) + ["-e", "bash", "-lc"]


def resolve_fps(args):
    """--fps auto: about --target-frames frames over the video (the teammate's advice: 150-400)."""
    if args.fps != "auto":
        args.fps_value = f"{float(args.fps):g}"
        return
    if args.dry_run:
        args.fps_value = "2"
        R.line("[reconstruction] dry run: --fps auto shown as 2 (the real run measures the video)")
        return
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    if args.backend == "wsl":
        inner = 'export PATH="$HOME/.pixi/bin:$PATH"; cd ' + shlex.quote(
            args.wsl_pipeline_dir or to_wsl_path(PIPELINE_DIR)) + " && pixi run -e gpu --frozen " + " ".join(
            shlex.quote(a) for a in probe + [to_wsl_path(args.video.resolve())])
        cmd = wsl_prefix(args) + [inner]
    else:
        cmd = probe + [str(args.video.resolve())]
    out = subprocess.run(cmd, check=False, capture_output=True, text=True, errors="replace")
    try:
        duration = float(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise PipelineError(f"could not read the video duration with ffprobe: {out.stderr[-500:]}") from exc
    fps = min(5.0, max(0.5, round(args.target_frames / duration * 4) / 4))
    args.fps_value = f"{fps:g}"
    R.line(f"[reconstruction] video {duration:.0f} s -> fps {fps:g} (~{int(duration * fps)} frames)")


def data_dir_exists(args, data_dir: str) -> bool:
    """True when the teammate pipeline's data/<name> folder already exists (locally or in WSL)."""
    if args.backend == "local":
        return Path(data_dir).exists()
    probe = subprocess.run(wsl_prefix(args) + [f"test -e {shlex.quote(data_dir)}"],
                           check=False, capture_output=True)
    return probe.returncode == 0   # wsl.exe failing to start also lands here as "missing"


def reconstruct(args, run_dir: Path, name: str) -> Path:
    """Runs the teammate pipeline into data/<name> and copies the results to <run>/recon."""
    cmd, data_dir = reconstruction_command(args, name)
    if args.dry_run:
        R.line("[reconstruction] dry run: " + " ".join(shlex.quote(c) for c in cmd))
        return run_dir / "recon"
    # The teammate pipeline never overwrites: if data/<name> exists it silently writes to
    # data/<name>_2, and copy_back would then copy the OLD folder's results. Refuse instead.
    if data_dir_exists(args, data_dir):
        raise PipelineError(f"the reconstruction folder {data_dir} already exists (an earlier run "
                            "with the same name): choose another --name")

    def stop_remote():
        if args.backend == "wsl":   # terminating wsl.exe does not stop the Linux processes
            # "[x]rest" matches "xrest" but not this shell's own command line (which holds "[x]rest").
            pattern = f"[{name[0]}]{name[1:]}"
            subprocess.run(wsl_prefix(args) + [f"pkill -f -- {shlex.quote(pattern)} || true"],
                           check=False, capture_output=True)

    run_streamed(cmd, run_dir, "reconstruction", on_cancel=stop_remote,
                 cwd=str(PIPELINE_DIR) if args.backend == "local" else None)
    R.stage("copy", "copying the training images, COLMAP model and splat into the run folder")
    return copy_back(args, run_dir, data_dir)


def copy_back(args, run_dir: Path, data_dir: str) -> Path:
    """Copies what the later stages need into <run>/recon (images/, sparse/0, the PLY, reports)."""
    recon = run_dir / "recon"
    ply_rel = f"results/ply/point_cloud_{args.steps - 1}.ply"
    wanted = ["images", "sparse/0", ply_rel, "aruco.json", "aruco.txt", "summary.txt",
              "params_v2.json", "diagnostics/report.txt", "results/cfg.yml"]
    if args.backend == "local":
        src = Path(data_dir)
        for rel in wanted:
            s = src / rel
            if s.is_dir():
                shutil.copytree(s, recon / rel)
            elif s.is_file():
                (recon / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, recon / rel)
    else:
        dst = to_wsl_path(recon.resolve())
        parts = [f"mkdir -p {shlex.quote(dst)}", f"cd {shlex.quote(data_dir)}"]
        for rel in wanted:   # cp --parents keeps the relative folders; missing optional files are skipped
            parts.append(f"if [ -e {shlex.quote(rel)} ]; then cp -r --parents {shlex.quote(rel)} {shlex.quote(dst)}/; fi")
        run_streamed(wsl_prefix(args) + [" && ".join(parts)], run_dir, "copy")
    if not (recon / ply_rel).is_file():
        raise PipelineError(f"the reconstruction finished but {ply_rel} is missing in {data_dir}")
    return recon


# ------------------------------------------------------------------ 3-5. our stages -----------

def find_ply(dataset: Path) -> Path:
    plys = sorted((dataset / "results" / "ply").glob("point_cloud_*.ply"),
                  key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    if not plys:
        raise PipelineError(f"no results/ply/point_cloud_*.ply in {dataset}")
    return plys[-1]


def check_dataset(dataset: Path):
    missing = [rel for rel in ("images", "sparse/0/images.bin", "sparse/0/cameras.bin")
               if not (dataset / rel).exists()]
    if missing:
        raise PipelineError(f"{dataset} is not a finished reconstruction (missing: {', '.join(missing)})")


def py(args) -> list[str]:
    """The interpreter of the non-SAM stages: the one running this script (project venv)."""
    return [sys.executable]


def cleanup(args, run_dir: Path, ply: Path) -> Path:
    if args.skip_cleanup:
        R.line("[cleanup] skipped (--skip-cleanup): using the trained PLY as it is")
        return ply
    out = run_dir / "cleanup"
    cmd = py(args) + [CLEAN, "--input", ply, "--out", out, "--preset", "gentle", "--name", "scene_clean.ply"]
    if args.dry_run:
        R.line("[cleanup] dry run: " + " ".join(shlex.quote(str(c)) for c in cmd))
        return out / "scene_clean.ply"
    run_streamed(cmd, run_dir, "cleanup")
    return out / "scene_clean.ply"


def segment(args, run_dir: Path, dataset: Path, ply: Path, prompts: list[dict], metric: bool) -> list[str]:
    """SAM 3 per prompt + labelling. Returns 'folder:id' entries of the detected objects."""
    seg = run_dir / "segmentation"
    views = seg / "views"
    if not args.dry_run and not Path(args.sam_python).is_file():
        raise PipelineError(f"SAM 3 python not found: {args.sam_python} (set --sam-python; see docs/PIPELINE.md)")
    cmd = py(args) + [SEG / "export_views.py", "--dataset", dataset, "--ply", ply, "--data-factor", "1",
                      "--no-normalize", "--out", views]
    results = []
    if args.dry_run:
        R.line("[segmentation] dry run: " + " ".join(shlex.quote(str(c)) for c in cmd))
    else:
        run_streamed(cmd, run_dir, "views")
    for k, item in enumerate(prompts, 1):
        check_cancel(run_dir)
        R.stage("segmentation", f"SAM 3 {k}/{len(prompts)}: '{item['prompt']}'")
        masks, result = seg / f"masks_{item['id']}", seg / f"result_{item['id']}"
        sam = [args.sam_python, SEG / "segment_frames.py", "--views", views, "--out", masks,
               "--prompt", item["prompt"], "--score", str(item["score"]), "--max-frames", str(args.sam_frames),
               "--device", args.sam_device]
        label = py(args) + [SEG / "label_splats.py", "--ply", ply, "--views", views, "--masks", masks,
                            "--out", result] + (["--meters-per-unit", "1"] if metric else [])
        if args.dry_run:
            R.line("[segmentation] dry run: " + " ".join(shlex.quote(str(c)) for c in sam))
            R.line("[segmentation] dry run: " + " ".join(shlex.quote(str(c)) for c in label))
            results.append(f"{result}:{item['id']}")
            continue
        run_streamed(sam, run_dir, f"sam3 {item['id']}")
        run_streamed(label, run_dir, f"label {item['id']}")
        geometry = json.loads((result / "geometry.json").read_text(encoding="utf-8"))
        if geometry.get("status") == "detected":
            results.append(f"{result}:{item['id']}")
            R.line(f"[segmentation] {item['id']}: {geometry.get('robot_count', 0):,} Gaussians")
        else:
            R.line(f"[segmentation] WARNING: '{item['prompt']}' not found ({geometry.get('status')}); "
                   "try another wording or a lower score (e.g. '{0}=0.3')".format(item["prompt"]))
    return results


def highlights(args, run_dir: Path, ply: Path, results: list[str]) -> Path | None:
    if not results:
        R.line("[highlights] no object was found: the scene loads without highlights")
        return None
    out = run_dir / "highlights"
    cmd = py(args) + [SEG / "export_highlights.py", "--ply", ply, "--result", *results, "--out", out]
    if args.dry_run:
        R.line("[highlights] dry run: " + " ".join(shlex.quote(str(c)) for c in cmd))
    else:
        run_streamed(cmd, run_dir, "highlights")
    return out


# ------------------------------------------------------------------ main ----------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="room video (.mp4, .mov, ...)")
    src.add_argument("--from-dataset", type=Path,
                     help="skip the reconstruction: a finished teammate run folder (images/, sparse/0, results/ply)")
    p.add_argument("--prompts", type=Path, help="text file with the objects to find (comma or line separated)")
    p.add_argument("--prompt-text", help="the objects as text instead of --prompts")
    p.add_argument("--out", type=Path, default=REPO / "outputs" / "runs", help="parent folder of the run folder")
    p.add_argument("--name", help="run folder name (default <video>_<date_time>)")
    p.add_argument("--dry-run", action="store_true", help="print every command without running anything")
    g = p.add_argument_group("reconstruction (teammate pipeline)")
    g.add_argument("--backend", choices=["auto", "wsl", "local"], default="auto",
                   help="auto = wsl on Windows, local on Linux")
    g.add_argument("--wsl-distro", help="WSL distribution (default: the default one)")
    g.add_argument("--wsl-pipeline-dir", help="virtual_or_pipeline folder as a Linux path inside WSL "
                   "(default: this repo via /mnt/<drive>; faster: a clone in the WSL home)")
    g.add_argument("--steps", type=int, default=30000, help="training steps (30000 = our best-quality setting)")
    g.add_argument("--fps", default="auto", help="frames kept per second of video, or auto")
    g.add_argument("--target-frames", type=int, default=350, help="frames aimed at by --fps auto")
    g.add_argument("--aruco", type=float, help="ArUco marker side in cm (scene in meters); omit without markers")
    g.add_argument("--max-side", type=int, default=1920)
    g.add_argument("--candidates", type=int, default=5)
    g.add_argument("--min-sharpness", type=float, default=0.3)
    g.add_argument("--saturated-weight", type=float, default=1.0, help="1 = white, bright rooms")
    g.add_argument("--cap-max", type=int, default=1_500_000, help="maximum number of Gaussians")
    g.add_argument("--depth", choices=["large", "base", "small", "off"], default="large")
    g.add_argument("--gpu-load", type=float, default=1.0)
    g = p.add_argument_group("our stages")
    g.add_argument("--skip-cleanup", action="store_true")
    g.add_argument("--sam-python", default=sys.executable, help="python with torch + transformers for SAM 3")
    g.add_argument("--sam-device", choices=["auto", "cuda", "xpu", "cpu"], default="auto")
    g.add_argument("--sam-frames", type=int, default=0, help="frames SAM 3 looks at (0 = all)")
    g.add_argument("--sam-score", type=float, default=DEFAULT_SCORE, help="default detection threshold")
    a = p.parse_args(argv)
    if a.backend == "auto":
        a.backend = "wsl" if os.name == "nt" else "local"
    if not a.prompts and a.prompt_text is None:
        p.error("give --prompts FILE or --prompt-text TEXT")
    a.sam_python = resolve_executable(a.sam_python)
    return a


def resolve_executable(value: str) -> str:
    """Absolute path of an interpreter given as a path (relative to the cwd or the repo) or a name on PATH."""
    for candidate in (Path(value), REPO / value):
        if candidate.is_file():
            return str(candidate.resolve())
    found = shutil.which(value)
    return found or value   # checked before the first SAM 3 call (clear error there)


def main(argv=None) -> int:
    args = parse_args(argv)
    name = safe_name(args.name) if args.name else run_name(args.video, args.from_dataset)
    run_dir = (args.out / name).resolve()
    try:
        if args.name and name != args.name:
            R.line(f"Run name '{args.name}' -> '{name}' (only letters, digits, _ and - are kept)")
        if run_dir.exists():
            raise PipelineError(f"{run_dir} already exists: choose another --name")
        run_dir.mkdir(parents=True)
        R.open(run_dir / "pipeline.log")
        text = args.prompts.read_text(encoding="utf-8-sig") if args.prompts else args.prompt_text
        prompts = parse_prompts(text, args.sam_score)
        if not prompts:
            raise PipelineError("the prompts are empty: write e.g. 'robotic arm, white box'")
        (run_dir / "prompts.txt").write_text(text, encoding="utf-8")
        (run_dir / "run.json").write_text(json.dumps(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=1), encoding="utf-8")
        R.line(f"Run folder: {run_dir}")
        R.line("Objects: " + ", ".join(f"{p['prompt']} (score {p['score']:g})" for p in prompts))
        t0 = time.time()

        if args.video:
            if not args.video.is_file():
                raise PipelineError(f"video not found: {args.video}")
            if args.video.suffix.lower() not in VIDEO_TYPES:
                raise PipelineError(f"not a video file: {args.video.name} ({', '.join(sorted(VIDEO_TYPES))})")
            if args.backend == "wsl" and os.name == "nt" and not args.dry_run and shutil.which("wsl.exe") is None:
                raise PipelineError("WSL2 is not installed (wsl.exe not found); see docs/PIPELINE.md")
            R.stage("reconstruction", "frames, COLMAP, depth and gsplat training (the long part: about an hour)")
            resolve_fps(args)
            dataset = reconstruct(args, run_dir, name)
        else:
            dataset = args.from_dataset.resolve()
            check_dataset(dataset)
            R.stage("copy", f"using the existing reconstruction {dataset}")
        check_cancel(run_dir)

        if args.dry_run and args.video:   # nothing was trained: show the path the real run would use
            trained = dataset / f"results/ply/point_cloud_{args.steps - 1}.ply"
        else:
            trained = find_ply(dataset)
        metric = (dataset / "aruco.json").is_file() or bool(args.aruco)
        R.stage("cleanup", "removing floaters and invisible Gaussians (delete-only)")
        ply = cleanup(args, run_dir, trained)
        check_cancel(run_dir)

        R.stage("segmentation", f"SAM 3 on {len(prompts)} object(s)")
        results = segment(args, run_dir, dataset, ply, prompts, metric)
        check_cancel(run_dir)

        R.stage("highlights", "writing the Unity highlight set")
        hl = highlights(args, run_dir, ply, results)

        found = [r.rpartition(":")[2] for r in results]
        result = {"version": 1, "run_dir": run_dir, "ply": ply, "highlights": hl, "metric": metric,
                  "meters_per_unit": 1.0 if metric else None,
                  "objects": found, "not_found": [p["id"] for p in prompts if p["id"] not in found],
                  "dataset": dataset, "minutes": round((time.time() - t0) / 60, 1),
                  "dry_run": args.dry_run}
        paths = ("run_dir", "ply", "highlights", "dataset")
        # On disk: paths relative to the repo, so a copied repo or outputs/ folder still opens.
        on_disk = {k: (portable(v) if k in paths and v is not None else v) for k, v in result.items()}
        (run_dir / "result.json").write_text(json.dumps(on_disk, indent=1), encoding="utf-8")
        R.stage("done", f"finished in {result['minutes']} min")
        # Live protocol line for the Unity process that started this run: absolute paths, since
        # it opens them right away on this machine and its working folder may be another one.
        R.event("RESULT", **{k: (str(Path(v).resolve()) if k in paths and v is not None else v)
                             for k, v in result.items()})
        return 0
    except Cancelled as exc:
        R.event("ERROR", message=str(exc), cancelled=True, run_dir=str(run_dir))
        return 2
    except (PipelineError, OSError) as exc:
        R.event("ERROR", message=str(exc), cancelled=False, run_dir=str(run_dir))
        return 1


if __name__ == "__main__":
    sys.exit(main())
