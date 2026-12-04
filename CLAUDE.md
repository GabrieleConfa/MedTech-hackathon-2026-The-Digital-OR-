# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Hackathon entry for "The Digital OR" (OR = operating room). Partner: BEC Medical GmbH (robotic
patient positioning and assistance systems). Mentor: Iryna Repinetska.

- **Core:** build a 3D model of an OR from multi-view images with 3DGS (3D Gaussian Splatting).
- **Advanced:** find the robot in the room: where it is and how far it is from its surroundings.
- **Why:** knowing where a robot is in the room is a first step toward safe robot motion next to
  patients. The reference scene is a hybrid OR: white robot arm next to the patient table, a C-arm
  (X-ray imaging arm), a monitor, staff.
- This is a **demo, not a validated safety system**. Never claim clinical or safety validation in
  code, docs or the pitch.

## Current status (checked 2026-12-03)

- **Scaffold only.** Every module in `src/digital_or/` is a docstring with TODOs; every script in
  `scripts/` exits with code 1 and prints `TODO: <name> is not implemented yet.` The notebook
  `notebooks/00_exploration.ipynb` only imports the package.
- **Data (2026-12-04):** `data/raw/sala/` = teammate's processed run of the OR video (COLMAP
  `images/` + `sparse/0/`, 232 frames 1920x1080, OPENCV camera with ~zero distortion; trained
  PLY `results/ply/point_cloud_6999.ply`, 660,595 Gaussians). Training: `data_factor 1`,
  `normalize_world_space false` (`results/cfg.yml`); `sim3.txt` is identity. Views exported to
  `outputs/seg_sala/views` (alignment checked visually). `pesi/` (weights) arrived empty.
- **Git:** branch `master`, no commits yet, everything untracked.
- **Dev laptop (Windows 11):** no NVIDIA GPU (`nvidia-smi`, `nvcc` missing), **COLMAP missing**,
  ffmpeg 8.0 present. Venv: Python 3.13.7, torch 2.15.0+cpu (CUDA unavailable), gsplat 1.5.3,
  viser 1.1.1, open3d 0.20.0, opencv 5.1, trimesh 5.2.2, scipy 1.18.1, PyYAML. **Not installed:**
  pycolmap, any SAM (Segment Anything Model) package.
- GPU training (gsplat) must run on the organizers' workstation. Its setup is TODO.
- `README.md` predates the decisions below (e.g. its roadmap places the robot at a fixed pose).
  Where they differ, this file wins.

## Unity viewer (sibling project, where the work happens now)

- The viewer, measurement and accuracy assessment are built in Unity at
  `unity/` (inside this repo since 2026-12-04). **Read its `CLAUDE.md` first** when working
  on the viewer: status, user rules, how to drive the open Editor, architecture, gotchas.
- **One-click pipeline (2026-12-04):** `scripts/run_pipeline.py` (stdlib only) = video + objects
  .txt -> teammate pipeline `src/virtual_or_pipeline` in WSL2 (frames, COLMAP, ArUco, depth, gsplat
  30k) -> `tools/splat_cleanup/clean_cpu.py --preset gentle` -> SAM 3 per object (`src/segmentation`)
  -> highlight set; one folder per run in `outputs/runs/`, `result.json` for Unity. Protocol lines
  `@@PROGRESS/@@RESULT/@@ERROR`, cancel = file `<run>/CANCEL`. `--dry-run` prints every command,
  `--from-dataset` skips the GPU part. Tests: `tests/test_run_pipeline.py`. Guide: `docs/PIPELINE.md`.
  The WSL2 part is untested (no NVIDIA GPU here). Unity start menu (`unity/Assets/DigitalOR/Launcher`)
  runs it. **No absolute paths in committed files** (user rule: anyone can download and run it).
- Key user rules (details there): never launch/close Unity from the shell (it runs elevated; the
  user opens Unity via Unity Hub, Claude only uses `unity command ... --project-path`); no
  assistant/LLM layer; say what you plan before larger work; no commits unless asked.
- Runs of `scripts/run_pipeline.py` are opened from the Unity start menu (no fixed paths). Older splats went to `unity/Assets/StreamingAssets/Splats/` and
  are selected in `Assets/DigitalOR/Config/SplatConfig.asset` (`sourcePath`).

## Pipeline and module map

```
images / video -> frames -> camera poses (SfM, COLMAP) -> 3DGS training (gsplat) -> viewer
                                                               |
                     metric scale -> robot localization -> clearance heatmap -> stereo view
```

| Step | Script (CLI only, parses args) | Module (logic) | Tools |
|---|---|---|---|
| 1. Frame extraction, drop blurry/duplicate frames | `scripts/extract_frames.py` | `ingest.py` | ffmpeg / OpenCV |
| 2. Camera poses with SfM (Structure from Motion) | `scripts/run_sfm.py` | `reconstruction.py` | COLMAP |
| 3. 3DGS training, export `.ply` | `scripts/train_splats.py` | `reconstruction.py` | gsplat, PyTorch |
| 3b. Clean the splat (haze, floaters) | `scripts/clean_splat.py` | `cleaning.py` | numpy, scipy `cKDTree` |
| 4. Interactive viewer | `scripts/view_scene.py` | `viewer.py` | viser (or Open3D) |
| 5. Robot localization and overlay | `scripts/overlay_robot.py` | `robot.py` | SAM, trimesh |
| 5a. SAM 3 segmentation -> labelled PLY (laptop, no CUDA) | `src/segmentation/run_after_gsplat.py` | `src/segmentation/*` (see its README) | transformers SAM 3 on XPU/CPU, numpy, OpenCV |
| Metric scale, clearance | TODO: no module yet | TODO | scipy `cKDTree` |

- `config.py` should hold paths (relative to the repo root) and per-run parameters from YAML.
- **Robot localization plan:** segment the robot in the training images with SAM, lift the 2D
  masks onto the Gaussians (project Gaussian centres into each masked view and vote), take the 3D
  points, centroid and bounding box. Optional refinement: ICP (iterative closest point) fit of a CAD
  (computer-aided design) or URDF (Unified Robot Description Format) model, if the partner provides
  one. Fallback: a mock arm and trajectory.
- **Clearance:** for every scene point, the distance to the nearest robot point via a KD-tree
  (k-dimensional tree), shown as a red-to-green heatmap with a live minimum-distance readout. Also
  computed against the patient table and the C-arm.
- **Stereo:** side-by-side rendering of two views offset by the eye distance, for the 3D glasses.
- **Fallback route:** if COLMAP fails on the real data, use point clouds (`.ply`/`.pcd`) with Open3D.

## Commands

Run from the repo root. `python` on the system PATH is the Windows Store stub, so activate the venv
or call `.venv/Scripts/python.exe` directly.

```powershell
.venv\Scripts\Activate.ps1                         # PowerShell (Git Bash: source .venv/Scripts/activate)
pytest                                             # verified: 10 passed
pytest tests/test_smoke.py::test_package_imports   # a single test
ruff check .                                       # verified: all checks pass (line length 100, py310)
```

- The pytest warning `PytestRemovedIn10Warning` comes from the `dash` plugin in `.venv` and does not matter.
- `tests/test_smoke.py` imports every module in its `MODULES` list. Add new modules there, and keep
  imports CPU-safe (import gsplat/CUDA code lazily) so the test passes on the laptop.
- `scripts/clean_splat.py <in.ply> [--min-opacity 0.05] [--dry-run] [-o out.ply]`: implemented
  (2026-12-04); writes `<name>_clean.ply`, never overwrites the input, prints what each filter
  (opacity, scale percentile, robust box + margin, isolated via k-NN) removed. On camera_v3 the
  opacity filter dominates: 79.5 % of Gaussians are below 0.05, 53 % below 0.02.
- `src/segmentation/` (2026-12-04, laptop version): COLMAP binaries read with numpy (`colmap_io.py`,
  same geometry as gsplat v1.5.3's loader incl. normalization); SAM 3 via transformers 5.26 on
  `--device auto` (CUDA > XPU > CPU), weights local in `models/sam3/` (HF format, git-ignored);
  CPU alpha-composited depth buffer replaces gsplat's CUDA render in `label_splats.py`. SAM 3 runs from `.venv-sam`
  (torch 2.15.0+xpu, transformers 5.26.0). Verified on `data/raw/sala`: SAM 3 ~1.2 s/frame on
  the Arc 140V (first frame ~15 s warm-up), arm found in 130/232 frames; labelling 112 s ->
  9,762 / 660,595 Gaussians, compact (0.6 x 1.4 x 1.7 units), outputs in `outputs/seg_sala/`.
  Also white_box (2,378) and ct_scanner (prompt "MRI machine", 18,791); `label_splats.py` keeps
  only the largest 3D group (drops look-alikes). `export_highlights.py` -> `outputs/seg_sala/highlights`,
  shown as switchable highlights in Unity (see its CLAUDE.md).
- **`data/sala_aruco_v2` (2026-12-04, current scene):** teammate's v2 run with 15 cm ArUco
  markers. COLMAP scaled by `sim3.txt` (0.41036 m per raw unit) before training, so `sparse/0` and
  `results/ply/point_cloud_19999.ply` (1,000,000 Gaussians, mcmc, `data_factor 1`,
  `normalize_world_space false`) are in **meters**, Y up, origin = marker 0 on the floor (checked:
  floor y = 0, table top ~0.93 m). Segmentation in `outputs/seg_aruco/` (`--no-normalize
  --meters-per-unit 1`, all 371 frames): robot_arm 7,708 (0.69 x 0.57 x 0.25 m, y 1.63-2.20 m),
  white_box 1,681 (0.31 x 0.16 x 0.23 m, on the blue cart, y 0.98-1.15 m); nearest centres 0.53 m.
  SAM 3 also hits look-alikes (monitor arm, table); the largest-group filter removes them.
  `outputs/seg_aruco/highlights` is what Unity loads.
- `tools/splat_cleanup/` (2026-12-04, branch `exp/splat-cleanup`, see its README): delete-only
  splat cleanup. SplatTransform 3.13.1 (local npm, WebGPU on the Arc) picks rows, `restore_rows.py`
  copies the original rows (SplatTransform re-encodes opacity bits and reorders properties);
  `clean_cpu.py` is the CPU route with `--protect-object highlights.json:robot_arm`;
  `verify_and_report.py` checks bit-exactness. Run `outputs/splat_cleanup/20261204_aruco_v2`:
  `st_gentle` (5.8 % removed, renders identical) is now THE Unity scene (user-approved);
  highlights remapped by `remap_highlights.py` -> `outputs/seg_aruco/highlights_st_gentle`; default/aggressive presets punch
  holes in the white walls (MCMC walls = many faint Gaussians). Checkpoint tag:
  `safe/pre-splat-cleanup`.
- **`data/sala_final_v1` (2026-12-04, FINAL dataset):** 431 frames, metric (m, Y up, floor y=0), gsplat MCMC
  1.5 M Gaussians. Full chain done; results + README in `outputs/finishv1/` (00 original, 01 cleaned,
  02 retrained full-res = BEST, 03 Difix VISUAL ONLY, each with `_highlights`; orbit videos V1-V3).
  SAM 3 views/masks in `outputs/seg_final/`. `label_splats.py --same-frame-ply` labels a retrained splat
  of the same COLMAP run with the existing views/masks. Tables: masks `outputs/seg_final/masks_table_{central,blue}`
  (prompts "surgical table" --score 0.3 / "blue table"; "patient table" finds nothing), Unity set
  `finishv1/02_..._BEST_highlights_tables` (`export_highlights.py --color id=r,g,b`).
- `tools/difix_remote/` (2026-12-04): NVIDIA Difix test on a remote workstation (host/user only in the git-ignored `manifest_local.txt`)
  (RTX 4000 Ada), everything in one sandbox folder (`$DIFIX_SANDBOX`, default `~/difix_sandbox`; the 2026-12-04 run used a dated name) (manifest copy:
  `manifest_local.txt`; ssh only with `-o BatchMode=yes`; the remote shell is `sh`, so pipe scripts to `bash -s`).
  Report: `outputs/difix/20261204_aruco_v2/REPORT.md`. Results: 2D Difix sharpens but invents
  content; the distilled splat `step3/point_cloud_st_gentle_difix_VISUAL_ONLY.ply` is no better than
  the control (`step3/control/..._control_no_difix.ply`, +10k steps without Difix: held-out PSNR
  27.8 -> 32.0). Retrained splats need new highlights. NVIDIA license: non-commercial only.
- Other pipeline stage scripts: TODO (all placeholders). COLMAP commands: TODO until COLMAP is installed.

## Conventions

- Everything in English: code, comments, docs, commit messages. In docs, spell out an acronym on
  first use.
- Python only, venv at `.venv`. Small, runnable scripts over frameworks; time-box experiments.
- ROS (Robot Operating System) is out of scope for the MVP (minimum viable product). Unity is used
  only for the viewer (see "Unity viewer" above), not for simulation.
- No patient data, credentials or large files in git. Large files go in `data/` and `outputs/`
  (ignored, as are `*.mp4`, `*.ply`, `*.splat`, `*.pcd`, `*.pt`, `*.ckpt` everywhere).
- **Ask before** installing system packages, using admin rights, or adding heavy dependencies (SAM,
  pycolmap, nerfstudio, model checkpoints). Do not commit unless asked.

## Domain gotchas

Items marked (unverified) come from the tools' documentation as remembered. Check them against the
installed versions before relying on them.

- **Metric scale:** SfM reconstructs in arbitrary units. Scale factor
  `s = known_real_length_m / same_length_in_scene_units`, taken from a known length in the room
  (TODO: which object). Multiply every distance, and the Gaussian scales, by `s`. **Never report
  meters without applying `s`.** Store `s` in config next to the reconstruction it belongs to: a
  new COLMAP run means a new `s`.
- **Up axis:** COLMAP's world frame has arbitrary orientation; the floor is not aligned with any
  axis. Align it (e.g. plane fit on the floor) before using "height" or a top-down view.
- **COLMAP poses (unverified):** `images.txt` stores world-to-camera rotation as a quaternion
  `QW QX QY QZ` (scalar first) and translation `t`; camera centre `C = -R^T t`. Camera axes follow
  OpenCV: +X right, +Y down, +Z forward.
- **gsplat (unverified):** `rasterization()` takes world-to-camera `viewmats` in the OpenCV
  convention and pinhole intrinsics `Ks`. Undistort images first (COLMAP `image_undistorter`, or a
  PINHOLE camera model). Scale the intrinsics whenever images are downscaled.
- **viser (unverified):** quaternions are `wxyz` (scalar first); camera frustums use the OpenCV
  convention. Open3D extrinsics are world-to-camera.
- **scipy:** `Rotation.as_quat()` returns `xyzw` (scalar last) by default. Use
  `scalar_first=True` or reorder before passing to COLMAP or viser.
- **OpenGL/nerfstudio-style frames** use +Y up, -Z forward: flip the Y and Z axes when converting
  from or to OpenCV.
- **3DGS `.ply` (unverified, trainer-dependent):** scales stored as log, opacity as logit, `rot_*`
  as an unnormalized `wxyz` quaternion, colour as spherical-harmonics coefficients (`f_dc_*`).
  Apply exp/sigmoid/normalize before using them.
- **Distances on Gaussians:** the centres ignore each Gaussian's extent, and floaters (low-opacity
  or stray Gaussians) create false minimum distances. Filter by opacity and outliers before the
  KD-tree, and say in the demo that distances are approximate.

## Priorities and checkpoints

1. Splat of the OR from multi-view images (MVP).
2. Metric scale fixed.
3. Robot found in the splat.
4. Clearance heatmap and minimum-distance readout.
5. Stereo view, then stretch goals: a language interface ("how far is the robot from the table?")
   mapped to structured scene queries, optionally with a small model fine-tuned on Adaption
   (adaptionlabs.ai, free sponsor credits); then plain-language risk summaries.

Rules: if the end-to-end chain does not run, build nothing else until it does. If COLMAP fails on
the real data, switch to the Open3D point-cloud route. Freeze features at least two hours before the
end (TODO: end time) and record a backup demo video.

## Open questions (TODO, do not guess)

- [ ] What data do we receive: real OR images, a simulated room, or our own captures? Format and
      resolution?
- [ ] Is a CAD or URDF model of the robot available?
- [ ] Hackathon length and end time, team size, who owns which track.
- [ ] Does Adaption support the model type we need (text only, or vision too)?
- [ ] Workstation setup: GPU model, CUDA version, is COLMAP installed, how do we move data?
- [ ] Which known real length in the room sets the metric scale?

## Out of scope

- ROS, Unity simulation, live pose streams (the capture is static).
- Any clinical or safety validation claim.
- Real patient data in the repository.
