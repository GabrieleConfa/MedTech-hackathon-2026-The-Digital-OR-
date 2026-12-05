# Digital OR

**From a phone video of an operating room to a navigable, measurable 3D scene, with the objects
you name highlighted.**

Drop a video into the app, type the objects to find (`robotic arm, white box`), press Start. One
pipeline reconstructs the room with 3D Gaussian Splatting (3DGS) in meters, removes floaters,
finds every object with SAM 3 (Segment Anything Model 3) and opens the Unity viewer: walk through
the room with WASD, measure distances, show the objects highlighted, and play the animated gap
measurement between two objects.

> **Demo only.** This is a hackathon prototype, not a validated measurement or safety system.
> Distances are approximate and must not be used for clinical or safety decisions.

## Try it now: download and run our best scene

No installation, no GPU pipeline, no Unity: a ready-to-run Windows build with our best
reconstruction of the operating room (1,405,250 Gaussians, in meters, with the robot arm, the
white box and the two tables highlighted).

1. Download `DigitalOR_Viewer_win64.zip` (358 MB) from the
   [latest release](https://github.com/GabrieleConfa/MedTech-hackathon-2026-The-Digital-OR-/releases/latest).
2. Unzip it anywhere outside a clone of this repository and start `Digital OR.exe`.
3. In the start menu: **Previous results** -> `finishv1_BEST_tables`.
4. Press `T` for the animated table-gap measurement, `F2` for the highlights, `M` to measure,
   WASD + right mouse to move, `F1` for all controls.

Needs Windows 10/11 64-bit and a GPU with DirectX 12. The scene is not in git (`*.ply` files
are too large); it ships only in the release. `README.txt` inside the zip holds the file's
size and SHA-256 to check a download.

---

## Contents

0. [Try it now: download and run our best scene](#try-it-now-download-and-run-our-best-scene)
1. [Challenge](#challenge)
2. [How it works](#how-it-works)
3. [The pipeline stage by stage](#the-pipeline-stage-by-stage)
4. [Requirements](#requirements)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Outputs](#outputs)
8. [The Unity viewer](#the-unity-viewer)
9. [How to film the video](#how-to-film-the-video)
10. [Results on our operating room](#results-on-our-operating-room)
11. [Troubleshooting and tuning](#troubleshooting-and-tuning)
12. [Tests and what was verified](#tests-and-what-was-verified)
13. [Repository layout](#repository-layout)
14. [Limitations](#limitations)
15. [Licenses](#licenses)
16. [Team and acknowledgements](#team-and-acknowledgements)

---

## Challenge

| | |
|---|---|
| **Title** | The Digital OR (OR = operating room) |
| **Question** | How can we transform a real operating room into an interactive, realistic 3D environment? |
| **Partner** | BEC Medical GmbH (robotic patient positioning and assistance systems) |
| **Mentor** | Iryna Repinetska |
| **Core goal** | A 3D model of an OR from multi-view images with 3DGS |
| **Advanced goal** | Find the robot in the room: where it is and how far it is from its surroundings |
| **Why** | Knowing where a robot is in the room is a first step toward safe robot motion next to patients |

---

## How it works

```
 ┌──────────────────────────────┐
 │ Unity start menu             │  video (.mp4 / .mov) + objects text
 │ (or a terminal)              │  "robotic arm, white box, surgical table=0.3"
 └──────────────┬───────────────┘
                │ starts scripts/run_pipeline.py (Python, standard library only)
                ▼
 1. RECONSTRUCTION ── WSL2 / Linux + NVIDIA GPU ── src/virtual_or_pipeline
      sharpest frames → COLMAP camera poses → upright scene → ArUco metric scale (meters)
      → uniform exposure + saturated-pixel weights + depth maps (Depth Anything V2)
      → gsplat MCMC training (30,000 steps, depth loss, in-training cleanup) → diagnostics
 2. COPY BACK ──────── images, COLMAP model, PLY, reports → outputs/runs/<run>/recon
 3. CLEANUP ────────── tools/splat_cleanup/clean_cpu.py --preset gentle (delete-only)
 4. SEGMENTATION ───── src/segmentation: SAM 3 per object on the training frames,
                       2D masks lifted onto the Gaussians of the cleaned splat
 5. HIGHLIGHTS ─────── one highlight set for Unity (highlights.json + <id>.labels)
 6. result.json ────── the Unity app opens the viewer with the PLY and its highlights
                │
                ▼
 ┌──────────────────────────────┐
 │ Unity viewer                 │  WASD navigation, measurements with error, highlights,
 │                              │  gap sequence (T), JSON command console
 └──────────────────────────────┘
```

On Windows the GPU part runs inside WSL2 (Windows Subsystem for Linux); every other stage runs on
Windows. On Linux everything runs natively (`--backend local`).

---

## The pipeline stage by stage

### 1. Reconstruction (`src/virtual_or_pipeline`, teammate pipeline)

Entry point: `pipeline_v2_processed.sh VIDEO STEPS FPS [options]`, run in the pixi `gpu`
environment (Python 3.12, PyTorch 2.13 with CUDA 12.9, COLMAP 4.2.1, gsplat 1.5.3, ffmpeg 9.0.2,
OpenCV 5.0 with ArUco). `run_pipeline.py` calls it with our operating-room recipe.

| Step | What happens | Main options (value used by `run_pipeline.py`) |
|---|---|---|
| Frames | For every kept frame, decodes several candidates and keeps the sharpest; drops duplicates and blurry frames; HDR (iPhone) is tone-mapped to SDR with a fixed curve | FPS (`--fps auto` ≈ 350 frames), `--candidates 5`, `--min-sharpness 0.3`, `--max-side 1920` |
| COLMAP | Camera poses (exhaustive matching up to 500 frames), scene turned upright (Y up) | — |
| ArUco scale | 4×4 ArUco markers (OpenCV dictionary 4x4_50) are triangulated; scale from their true side, floor at Y = 0, origin at the centre of marker 0, walls aligned with X/Z. Applied before training, so the PLY is **in meters**. Report: `aruco.txt` | `--aruco 15` (side of the black square in cm; omit without markers) |
| Exposure | Uniform exposure and white balance per image and channel, estimated from COLMAP points seen in several images | default `channels` |
| Saturated pixels | Lamps and halos count less in the loss | `--saturated-weight 1` (for white, bright rooms) |
| Depth | A depth map per frame with Depth Anything V2, brought to COLMAP scale | `--depth large` (`small` = Apache 2.0) |
| Training | gsplat MCMC, depth loss, random background, maximum Gaussian radius, no needles | STEPS `30000`, `--cap-max 1500000`, `--gpu-load 1.0` |
| In-training cleanup | At 85 % of the steps: opacity < 0.005, outside the room box, or in front of the surface seen by the cameras ("empty space") are removed; training then fills any holes | defaults |
| Diagnostics | Report of problems found and what to do, 360° turn renders, plots | `diagnostics/report.txt` |

Every run writes a new folder `virtual_or_pipeline/data/<name>/`; `run_pipeline.py` gives it a
unique name and copies what the next stages need back into the run folder.
Full parameter list: `src/virtual_or_pipeline/requirements.txt`, `docs/V2_CHANGES.md`,
`docs/PARAMETERS.md`, `./pipeline_v2_processed.sh -h`.

### 2. Copy back

`images/`, `sparse/0`, the trained PLY, `aruco.json`/`aruco.txt`, `summary.txt`,
`params_v2.json`, `diagnostics/report.txt` and `results/cfg.yml` go to `<run>/recon/`.

### 3. Cleanup (`tools/splat_cleanup/clean_cpu.py --preset gentle`)

Delete-only: rows are removed, the kept rows stay **bit-identical** (positions, colours, scales),
so coordinates and measurements do not change. The `gentle` preset removes NaN values,
near-invisible Gaussians (opacity < 0.005), statistical outliers (16 neighbours, beyond mean +
4 standard deviations) and tiny stray clusters (fewer than 20 Gaussians within 1 % of the scene
size). On our final scene it removed 3.8 % of 1.5 million Gaussians with no visible change in the
renders. Stronger presets (`default`, `aggressive`) punch holes in plain white walls, which MCMC
builds from many faint Gaussians. `--skip-cleanup` skips this stage.

### 4. Segmentation (`src/segmentation`)

1. `export_views.py`: the training views with their COLMAP cameras.
2. `segment_frames.py`, once per object: SAM 3 (Hugging Face `transformers`) finds the text
   prompt in the frames (`--sam-frames 0` = all frames; default detection threshold 0.5, per
   object with `prompt=score`). Device: CUDA, then Intel XPU, then CPU.
3. `label_splats.py`: lifts the 2D masks onto the Gaussians. For up to 16 views, a CPU depth
   buffer composites the Gaussians front to back; a Gaussian votes only where its depth is within
   4 % of the visible surface. It is labelled when seen in ≥ 3 views with ≥ 70 % inside the mask.
   Only the largest connected 3D group is kept, which drops look-alikes elsewhere in the room.

Objects SAM 3 does not find are listed as `not_found` and the run goes on.

### 5. Highlights (`src/segmentation/export_highlights.py`)

One folder per run: `highlights.json` (id, prompt, colour, count, bounding box, median, and the
SHA-256 of the PLY) plus `<id>.labels` (one byte per Gaussian, in PLY row order). Unity checks
the SHA-256, so labels are never shown on a different PLY. Fixed colours:
`--color id=r,g,b` (0–1).

### 6. `result.json`

Paths of the PLY and the highlight set, metric or not, objects found and not found, minutes. The
Unity start menu reads it and opens the viewer.

---

## Requirements

| Part | Needs |
|---|---|
| Reconstruction | Linux x86_64 or Windows with WSL2; NVIDIA GPU with ≥ 8 GB (tested by the teammate on an RTX 5060 Laptop); NVIDIA driver ≥ 575 (CUDA 12.9); pixi ≥ 0.78; ~16 GB disk for the environment + 1.5–3 GB per video |
| Cleanup, highlights | Python 3.10+ (developed with 3.13), `requirements.txt` |
| SAM 3 | A second Python environment with PyTorch and `transformers` 5.26.0; SAM 3 weights in Hugging Face format in `models/sam3/`. A GPU is recommended; CPU works, slowly |
| Viewer | Unity 6000.6.3f1 (Built-in render pipeline, Direct3D 12); Windows for drag and drop and the file dialog |

---

## Installation

### A. Reconstruction on a Windows PC with an NVIDIA GPU (WSL2)

1. Install the current NVIDIA Windows driver (575 or newer). WSL2 uses the Windows driver: do
   **not** install a Linux NVIDIA driver inside WSL.
2. PowerShell as administrator: `wsl --install -d Ubuntu`, reboot, create the Linux user.
3. In the Ubuntu terminal: `nvidia-smi` must show the GPU.
4. `sudo apt install curl`, then `curl -fsSL https://pixi.sh/install.sh | sh`, reopen the terminal.
5. Clone the repository **inside the Linux file system** (much faster than `/mnt/c`):
   ```bash
   git clone <repo-url> ~/digital-or
   cd ~/digital-or/src/virtual_or_pipeline
   ./setup.sh          # 20-40 min, ~16 GB; "./setup.sh small" = Apache-licensed depth model
   ```
   `setup.sh` checks the GPU and driver, builds the pixi environment, compiles fused-ssim for your
   GPU, downloads the gsplat v1.5.3 training scripts and Depth Anything V2, and tests everything.
6. Tell the pipeline where it is: Unity start menu > Settings > "virtual_or_pipeline inside WSL"
   = `/home/<you>/digital-or/src/virtual_or_pipeline`, or `--wsl-pipeline-dir` on the command
   line. Left empty, the Windows clone is used through `/mnt/c` (works, slower).

On Linux, run steps 3–5 natively and use `--backend local` (the default on Linux).

### B. Windows side (cleanup, SAM 3, highlights)

From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

py -3.13 -m venv .venv-sam
# CUDA build of PyTorch for your GPU: pick the command at https://pytorch.org/get-started/locally/
.venv-sam\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/<cuda-tag>
.venv-sam\Scripts\python.exe -m pip install "transformers==5.26.0" pillow numpy
```

Put the SAM 3 weights in Hugging Face `transformers` format (`config.json`, `*.safetensors`,
processor and tokenizer files) into `models/sam3/` (git-ignored). The original `sam3.pt`
checkpoint does not load. Details: `src/segmentation/README.md`.

### C. Unity app

- **Editor:** Unity Hub > Add project from disk > the `unity/` folder (Unity 6000.6.3f1). Open
  `Assets/DigitalOR/Scenes/StartMenu.unity` and press Play.
- **Windows app to share:** File > Build Profiles > Windows, build into `unity/Builds/`
  (git-ignored). The app finds the repository by walking up from its own folder. A build kept
  somewhere else finds it through the environment variable `DIGITAL_OR_REPO`, or through Settings
  in the start menu. The pipeline is Python, so the app needs a clone of the repository.

No absolute paths are stored anywhere in the repository: the start menu detects the repository,
`.venv` and `.venv-sam` by itself, and Settings (saved per user) can change them.

---

## Usage

### From the Unity app

1. **Video:** drop it on the window (built Windows app), click **Browse...** (also in the
   Editor) or paste the path.
2. **Objects:** comma separated, e.g. `robotic arm, white box, surgical table=0.3`.
   `=0.3` lowers that object's detection threshold (default 0.5) when SAM 3 misses it.
3. **Options:** ArUco markers and their side in cm (scene in meters; without markers calibrate
   in the viewer before measuring), training steps (30,000), SAM 3 frames (0 = all).
4. **Start.** The menu shows the stage, a progress bar, elapsed time and the live log.
   **Cancel** stops the run, also inside WSL.
5. When the PLY is ready the viewer opens. F10 goes back to the menu.

**Existing reconstruction (SAM 3 only)** reruns cleanup, SAM 3 and highlights on a finished
reconstruction folder (for other objects, without the GPU part). **Previous results** reopens a
finished run instantly.

### From a terminal

```powershell
# full pipeline
.venv\Scripts\python.exe scripts\run_pipeline.py --video room.mov --prompts objects.txt --aruco 15 `
    --sam-python .venv-sam\Scripts\python.exe --wsl-pipeline-dir /home/<you>/digital-or/src/virtual_or_pipeline

# print every command without running anything
.venv\Scripts\python.exe scripts\run_pipeline.py --video room.mov --prompt-text "robotic arm, white box" --dry-run

# objects only, on a finished reconstruction
.venv\Scripts\python.exe scripts\run_pipeline.py --from-dataset data\sala_final_v1 --prompts objects.txt
```

**Objects file (`.txt`):** objects separated by commas, semicolons or new lines; `#` starts a
comment; duplicates are dropped; `name=score` sets that object's threshold (0–1). The id of each
object is its name in lower case with `_` (`robotic arm` → `robotic_arm`).

```text
robotic arm
white box
surgical table=0.3   # the CT patient couch needs a lower threshold
blue table
```

**Options** (`--help` prints them all):

| Option | Default | Meaning |
|---|---|---|
| `--video` / `--from-dataset` | — | the room video, or a finished reconstruction folder (`images/`, `sparse/0`, `results/ply`) |
| `--prompts` / `--prompt-text` | — | objects file, or the objects as text |
| `--out` | `outputs/runs` | parent folder of the run folder |
| `--name` | `<video>_<date_time>` | run folder name |
| `--dry-run` | off | print the commands, run nothing |
| `--backend` | `auto` | `wsl` on Windows, `local` on Linux |
| `--wsl-distro` | default distribution | WSL distribution |
| `--wsl-pipeline-dir` | this repo via `/mnt/<drive>` | `virtual_or_pipeline` as a Linux path |
| `--steps` | `30000` | training steps (7,000 for a quick test) |
| `--fps` | `auto` | frames per second of video; `auto` = `--target-frames` / duration, 0.5–5 |
| `--target-frames` | `350` | frames aimed at by `--fps auto` |
| `--aruco` | off | marker side in cm; scene in meters |
| `--max-side` | `1920` | frame size limit in pixels |
| `--candidates` | `5` | candidate frames per kept frame |
| `--min-sharpness` | `0.3` | drop frames below this fraction of the median sharpness |
| `--saturated-weight` | `1.0` | loss weight of saturated pixels (1 = white, bright rooms) |
| `--cap-max` | `1500000` | maximum number of Gaussians |
| `--depth` | `large` | Depth Anything V2 model: `large`, `base`, `small`, `off` |
| `--gpu-load` | `1.0` | fraction of time the GPU works (lower = cooler laptop, slower) |
| `--skip-cleanup` | off | use the trained PLY as it is |
| `--sam-python` | the current Python | Python with PyTorch + transformers for SAM 3 |
| `--sam-device` | `auto` | `cuda`, `xpu`, `cpu` |
| `--sam-frames` | `0` | frames SAM 3 looks at (0 = all) |
| `--sam-score` | `0.5` | default detection threshold |

Exit codes: 0 done, 1 error, 2 cancelled.

---

## Outputs

Every run gets its own folder, never overwritten:

```
outputs/runs/<video>_<YYYYMMDD_HHMMSS>/
├── pipeline.log            the whole log
├── run.json, prompts.txt   the inputs of the run
├── recon/                  training images, COLMAP model (sparse/0), trained PLY,
│                           aruco.txt, summary.txt, diagnostics/report.txt
├── cleanup/
│   ├── scene_clean.ply     ← the scene Unity loads
│   ├── result.json         what each filter removed
│   └── kept_indices.npy    row map from the trained PLY
├── segmentation/           views, SAM 3 masks, labelling result per object
├── highlights/             highlights.json + <id>.labels  ← the highlight set Unity loads
└── result.json             summary for Unity
```

`result.json` (example; paths are relative to the repository root, so a copied repository or
`outputs/` folder still opens on another machine; only folders outside the repository are stored
as absolute paths):

```json
{
  "version": 1,
  "run_dir": "outputs/runs/room_20261204_235011",
  "ply": "outputs/runs/room_20261204_235011/cleanup/scene_clean.ply",
  "highlights": "outputs/runs/room_20261204_235011/highlights",
  "metric": true,
  "meters_per_unit": 1.0,
  "objects": ["white_box", "blue_table"],
  "not_found": [],
  "dataset": "outputs/runs/room_20261204_235011/recon",
  "minutes": 12.5,
  "dry_run": false
}
```

**Protocol for other front ends:** stdout carries `@@PROGRESS {"stage","index","total","message"}`
when a stage starts (`reconstruction`, `copy`, `cleanup`, `segmentation`, `highlights`, `done`),
`@@RESULT {...}` (the content of `result.json`, with absolute paths) at the end, or
`@@ERROR {"message","cancelled","run_dir"}`. Every other line is log text. To cancel, create the
file `<run_dir>/CANCEL`: the running stage is stopped within a second (inside WSL too).

---

## The Unity viewer

Built in Unity 6000.6.3f1 with [aras-p/UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting)
v2.0.0 (MIT). Modules: Splat (loading, orientation, robust bounds, start pose, picking, cleaning,
highlights), Navigation, Measurement, Registry, Commands (JSON interface), UI, Launcher (start
menu). Code: `unity/Assets/DigitalOR/` (one folder per module).

### Controls (F1 shows them in the app)

| Key / mouse | Action |
|---|---|
| Right drag | look around / orbit |
| W A S D, Q / E | move, down / up; Shift faster, Ctrl slower; scroll = speed / zoom |
| O | fly / orbit mode |
| F / H | focus the last object / overview of the whole scene |
| Left click | select |
| M | measure: two clicks = one distance (repeatable); Backspace removes the last |
| C | calibrate the scale with a known length (not needed with ArUco markers) |
| K | add a check length (tape-measured) for the accuracy report |
| T | gap sequence between two highlighted objects (5 s animation, length ± error) |
| F2 | cleaning and highlights panel (opacity threshold, highlight switches) |
| F3 | hide / show the whole HUD |
| F10 | back to the start menu |
| 1..9 / Alt+1..9 | go to / save a viewpoint |
| \` | JSON command console (Ctrl+Enter runs) |
| Esc | cancel the current mode |

### Measurements and their error

- **Scale:** with ArUco markers the scene is in meters from the start ("ArUco markers
  (pipeline)"). Without markers, calibrate with C on a known length; distances are never shown in
  meters before that.
- **Picking:** a click marches through the Gaussians' shapes and stops where the accumulated
  opacity reaches 0.5, i.e. the surface you see.
- **Check lengths (K):** tape-measured lengths, not used for calibration; the report gives the
  error per check, mean absolute error, RMSE, the implied scale and repeatability, with CSV export.
- **Gap sequence (T):** highlights object A (red), then object B (blue), then a line grows
  between their facing sides. Gap = from the closest 2 % of point pairs between the two
  voxel-thinned point sets. Error = √(edge² + (scale error × length)²): edge = spread of the
  closest distances + Gaussian size; scale error = mean relative error of the check lengths, or
  an **assumed 1 %** if there are none (labelled "assumed"). Objects `table_central` and
  `table_blue` by default; otherwise the first two objects of the highlight set.

### JSON command interface

`{"version":1,"command":"<name>","args":{...}}` from the console or a TCP socket on
`127.0.0.1:5055` (JSON lines). Commands include `look_at`, `fly_to`, `measure_distance`,
`set_scale`, `list_objects`, `get_object_info`, `highlight_object`, `set_highlight`,
`add_check_length`, `assess_measurements`, `load_splat`, `set_min_opacity`. The console's
"Schema" button lists them all with their arguments.

---

## How to film the video

The video matters more than any parameter (from the teammate's guide):

- Landscape, 1× lens, no zoom. **HDR off**, exposure and focus locked, lights on before starting.
- Slowly. Never turn on the spot: walk along an arc while turning; a full turn ≥ 12 seconds.
- Three loops at three heights: ~1 m looking slightly up, eye level, ~2 m looking slightly down.
- First the perimeter looking at the centre, then loops around the important objects. What is not
  filmed from several sides will not come out.
- No people moving, never your own feet. On white walls always keep an edge or object in view.
- End where you started. Typical length 3–5 minutes.
- For meters: print 4×4 ArUco markers (dictionary 4x4_50), keep them flat, marker 0 on the floor.

---

## Results on our operating room

Hybrid OR at the hackathon: white robot arm next to the CT patient table, a CT scanner, monitors,
a blue cart. 3.5-minute iPhone video, 8 ArUco markers of 15 cm.

| | |
|---|---|
| Frames | 431 / 431 registered by COLMAP |
| Splat | ~1.5 million Gaussians, in meters (floor at y = 0, table top ≈ 0.93 m) |
| Cleanup (gentle) | 1,500,000 → 1,442,333 Gaussians (3.8 % removed) |
| Quality | retraining the cleaned splat to 30,000 steps at full resolution: 30.4 dB PSNR on held-out photos (23.8 dB before) |
| SAM 3 | robot arm, white box, CT patient table (`surgical table=0.3`), blue cart found |
| Gap CT table ↔ blue cart | 1.02 m ± 0.02 m (scale error assumed 1 %, approximate) |
| Our stages on a laptop | cleanup + SAM 3 (Intel Arc GPU, 40 frames, 2 objects) + highlights: 12.5 min |

The teammate's 15,000-step recipe took about 35 min (frames, COLMAP, depth) + 40 min (training)
on an RTX 5060 Laptop; 30,000 steps take longer.

---

## Troubleshooting and tuning

| Problem | What to do |
|---|---|
| "WSL2 is not installed" | Installation A.2 |
| `pixi: command not found` in the log | install pixi inside WSL (A.4); the script adds `~/.pixi/bin` to PATH |
| "the gsplat scripts are missing" | run `./setup.sh` in `virtual_or_pipeline` (inside WSL) |
| `$'\r': command not found` | the shell scripts have Windows line endings: re-checkout (the repo's `.gitattributes` keeps them LF) |
| CUDA out of memory | `--max-side 1920` (default), then `--cap-max 1000000` or `500000` |
| "no kernel image is available" | fused-ssim was compiled for another GPU: delete `.pixi/`, rerun `./setup.sh` |
| HDR / Vulkan error | film with HDR off (WSL usually has no Vulkan) |
| COLMAP registers few frames | almost always the video: see "How to film"; read `recon/diagnostics/report.txt` |
| Clouds in the room | `docs/V2_CHANGES.md` "Where to start tuning"; stronger cleanup with `tools/splat_cleanup` |
| GPU too hot (laptop) | `--gpu-load 0.6` (about 1.4× longer) |
| An object is "not found" | another wording, or a lower threshold (`white box=0.3`) |
| SAM 3 Python not found | Settings in the start menu, or `--sam-python` |
| The app does not find the repository | build into `unity/Builds/`, set `DIGITAL_OR_REPO`, or Settings |
| Wrong distances | without markers, calibrate (C) first; check with K and a tape measure |

---

## Tests and what was verified

```powershell
.venv\Scripts\python.exe -m pytest        # 21 tests: pipeline dry run, run names, WSL quoting, stream parsing, cancel, cleanup
.venv\Scripts\ruff.exe check .
```

Verified (2026-12-04, laptop without NVIDIA GPU): dry run of the whole chain; cleanup, SAM 3,
labelling and highlights for real on the existing reconstruction, started from the Unity start
menu with live progress and Cancel; the viewer opening the result (cleaned PLY, highlights,
meters, gap sequence); Unity compiles for the Editor and for a Windows player; all shell scripts
pass `bash -n`.

**Not yet run:** the WSL2/CUDA reconstruction through `run_pipeline.py` (no NVIDIA GPU on the
development laptop; the teammate ran the same pipeline natively on Linux) and drag and drop in a
built app. Watch `pipeline.log` in the run folder on the first real run.

---

## Repository layout

| Path | What |
|---|---|
| `scripts/run_pipeline.py` | the one-click pipeline (video + objects → scene + highlights) |
| `src/virtual_or_pipeline/` | teammate pipeline: video → COLMAP → ArUco → depth → gsplat (Linux, pixi, CUDA) |
| `tools/splat_cleanup/` | delete-only splat cleanup (CPU route in the pipeline; SplatTransform route for experiments) |
| `src/segmentation/` | SAM 3 on the training frames, labels per Gaussian, Unity highlight sets |
| `unity/` | the Unity app: start menu, viewer, measurement, highlights, JSON commands |
| `tests/` | pytest suite |
| `docs/PIPELINE.md` | pipeline guide (setup, use, troubleshooting) |
| `docs/CHALLENGE.md` | the hackathon challenge brief |
| `tools/difix_remote/` | NVIDIA Difix experiments on a remote GPU (not in the pipeline; visual only, non-commercial license) |
| `data/`, `outputs/`, `models/` | local data, results and weights (git-ignored) |

---

## Limitations

- Static capture: the scene is a snapshot, not a live view of a moving robot.
- Distances use Gaussian centres and surfaces estimated from semi-transparent splats: they are
  approximate (estimated errors of a few centimetres in our tests, not yet checked against a
  tape measure; larger at blurry or poorly filmed edges).
- SAM 3 needs a good wording per object and can hit look-alikes; only the largest 3D group is kept.
- Without ArUco markers the scale is arbitrary until calibrated in the viewer.
- Drag and drop works only in the built Windows app; the Editor uses Browse.
- Not a validated measurement or safety system; no clinical use.

---

## Licenses

- Depth Anything V2: `large` and `base` are CC BY-NC 4.0 (non-commercial only); `small` is
  Apache 2.0 (`./setup.sh small`, `--depth small`).
- SAM 3: its own license from Meta (check the terms of the weights you download).
- gsplat: Apache 2.0. COLMAP: BSD. conda-forge ffmpeg: GPL.
- aras-p UnityGaussianSplatting: MIT. The original 3DGS (INRIA) license is non-commercial.
- NVIDIA Difix (only in `tools/difix_remote`, not in the pipeline): non-commercial.
- **This repository: [MIT](LICENSE).** Third-party code, models and weights it uses or downloads
  keep their own licenses (above).

---

## Team and acknowledgements

Team:

- Zunaira Namal
- Marco Bertazzoli Cova
- Marco Fiorini
- Gabriele Confalonieri
- Emanuele De Simone

- **BEC Medical GmbH** for the challenge, and **Iryna Repinetska** for mentoring.
- The hackathon organizers for the workstation, 3D glasses and data.
- Open-source tools this project builds on: COLMAP, gsplat, pixi, Depth Anything V2, SAM 3,
  SplatTransform, aras-p UnityGaussianSplatting, PyTorch, OpenCV.
