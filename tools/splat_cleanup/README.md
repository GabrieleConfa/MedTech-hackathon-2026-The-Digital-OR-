# Splat cleanup (delete floaters, change nothing else)

Automatic cleanup of a trained 3DGS (3D Gaussian Splatting) PLY with no manual editing. The
cleanup **only deletes Gaussians**: robot detection projects the splat with the COLMAP camera
poses and the Unity measurements depend on its coordinates, so every kept Gaussian is copied
bit for bit, in its original order, with the input's properties, dtypes and property order.
`verify_and_report.py` checks this independently for every output and fails loudly otherwise.

This is a demo tool, not a validated safety or measurement system.

## Files

| file | step | what it does |
|---|---|---|
| `inspect_splat.py` | 1 | header, SH degree, bounding box, opacity/scale distributions, histograms |
| `run_splat_transform.ps1` | 2 | SplatTransform presets (NaN, floaters, cluster, opacity) on the GPU |
| `restore_rows.py` | 2 | turns a SplatTransform result into a bit-exact deletion (see below) |
| `clean_cpu.py` | 3, 4 | CPU cleaner (numpy, scipy, plyfile): NaN, opacity, fog, outliers, clusters, crop, protect boxes |
| `plyio.py` | all | shared PLY reading/writing and bit-exact row matching |
| `verify_and_report.py` | check | coordinate check, numbers, scatter views, camera renders, `REPORT.md` |

Opacity is stored as a logit and scales as natural logarithms in a 3DGS PLY. Every threshold
in these tools is applied after the sigmoid / exp (real opacity in [0, 1], real size in scene
units).

## Setup (once)

```powershell
cd tools\splat_cleanup
npm install            # installs @playcanvas/splat-transform 3.13.1 locally (node_modules, git-ignored)
cd ..\..
```

Python: the project `.venv` (numpy, scipy, plyfile, matplotlib, Pillow are already there).

## Run everything (from the repo root, PowerShell)

```powershell
$in  = "data\sala_aruco_v2\results\ply\point_cloud_19999.ply"
$run = "outputs\splat_cleanup\<run-id>"          # a NEW folder; nothing is ever overwritten
.venv\Scripts\python.exe tools\splat_cleanup\inspect_splat.py --ply $in --out $run\input
.\tools\splat_cleanup\run_splat_transform.ps1 -InputPly $in -RunDir $run           # st_gentle, st_default, st_aggressive
foreach ($p in "gentle","default","aggressive") {
  .venv\Scripts\python.exe tools\splat_cleanup\clean_cpu.py --input $in --out $run\cpu_$p --preset $p
}
.venv\Scripts\python.exe tools\splat_cleanup\verify_and_report.py --input $in --run-dir $run `
  --dataset data\sala_aruco_v2 --object-labels robot_arm=outputs\seg_aruco\result_arm\labels.npy
```

Each output folder holds the cleaned PLY, `result.json` (counts per filter, parameters, exact
command) and `kept_indices.npy` (the input row of every kept Gaussian).

## Why SplatTransform's own PLY is not used directly

SplatTransform 3.13.1 keeps positions, rotations, scales and colours bit-identical and keeps the
row order, but it rewrites the property order and re-encodes opacity (it holds opacity after the
sigmoid internally and writes the logit back): on our splat ~5 % of the opacities change in the
last bits (max 4e-5). That breaks the "attributes unchanged" rule, so SplatTransform only decides
WHICH Gaussians stay; `restore_rows.py` then copies those rows from the input. The raw deviation
is recorded in `result.json` (`raw_output_check`).

The camera previews use SplatTransform's WebGPU rasterizer (no CUDA on the laptop). It turns PLY
data by 180 degrees about Z on load (like SuperSplat), so the preview camera is turned the same
way. This affects only the previews, never the files.

## CPU cleaner options (`clean_cpu.py --help`)

Presets `gentle | default | aggressive`; any value can be overridden: `--min-opacity`,
`--fog/--no-fog`, `--fog-scale`, `--fog-opacity`, `--outlier-k`, `--outlier-std`,
`--cluster-radius`, `--min-cluster-size`, `--crop-box`. Radius defaults are fractions of the
scene diagonal (recorded as absolute values in `result.json`).

## Protecting the robot (`--protect-box`, `--protect-object`)

Thin real structures (robot links, cables, edges) look like outliers. Inside a protect box only
the NaN filter acts. Coordinates are in the splat's own frame (for `sala_aruco_v2`: meters,
Y up, origin = ArUco marker 0 on the floor).

- **From our segmentation (easiest):** `--protect-object outputs\seg_aruco\highlights\highlights.json:robot_arm`
  reads `box_min`/`box_max` of that object (the 2-98 % box of its SAM-labelled Gaussians,
  written by `src/segmentation/export_highlights.py`) and enlarges it by `--protect-margin`
  (default 0.10). The same box is in the file if you want to copy it by hand:
  `"box_min": [x, y, z], "box_max": [X, Y, Z]` -> `--protect-box x,y,z,X,Y,Z`.
- **From SuperSplat:** SuperSplat sets Rotation Z = 180 when it loads our PLY. Set the splat's
  rotation back to 0 first, so the coordinates it shows are the file's own; then read the
  min/max corners of a selection box around the robot and pass them as
  `--protect-box xmin,ymin,zmin,xmax,ymax,zmax`.

## Unity

A cleaned PLY is a new file: set `SplatConfig.sourcePath` to it. Its SHA-256 and row count
differ from the original, so the segmentation highlights (one byte per row of the original)
do not load for it until they are re-exported for the cleaned file; `kept_indices.npy` maps
them (`labels_clean = labels[kept_indices]`).
