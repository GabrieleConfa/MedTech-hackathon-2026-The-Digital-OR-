# Segmentation after training (SAM 3, runs on the laptop)

Finds an object (default prompt: `robotic arm`) in the training frames with SAM 3 and transfers
the 2D masks onto the Gaussians of the trained 3DGS PLY. **No NVIDIA GPU is needed:** SAM 3 runs
on the Intel Arc GPU (XPU) or the CPU, and the depth test that used gsplat's CUDA renderer is
replaced by a CPU depth buffer.

```
COLMAP dataset + PLY -> export_views.py -> segment_frames.py (SAM 3) -> label_splats.py
                        frames + poses      one mask per frame          labels per Gaussian
```

This is a demo pipeline, not a validated measurement or safety system.

## What you need on the PC

1. **The COLMAP dataset the splat was trained on:** `images/` and `sparse/0/` (`cameras.bin`,
   `images.bin`, `points3D.bin`). If you trained with `data_factor > 1`, also copy
   `images_<factor>/` if it exists (otherwise the frames are downscaled from `images/`).
2. **The PLY** from the same training run, as exported (not cleaned, not moved).
3. **The training settings:** `data_factor` and `normalize_world_space` (gsplat
   `simple_trainer.py` defaults: 4 and true).
4. **SAM 3 weights in Hugging Face transformers format** in `models/sam3/` at the repo root:
   `config.json`, `*.safetensors` and the processor files (`processor_config.json` /
   `preprocessor_config.json`, tokenizer files). The original `sam3.pt` checkpoint does not load.
   `models/` is git-ignored.

Supported cameras: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV (fisheye is not).

## Environments

- **Project `.venv`** (Python 3.13, CPU PyTorch): runs `export_views.py` and `label_splats.py`
  (numpy, OpenCV, Pillow, all already installed). SAM 3 also runs here on the CPU once
  `transformers` is installed.
- **`.venv-sam`** (optional, for speed): PyTorch XPU build + transformers, so SAM 3 runs on the
  Arc 140V GPU. Needs the current Intel graphics driver.

```powershell
# CPU only: add transformers to the project venv
.venv\Scripts\python.exe -m pip install "transformers==5.26.0"

# Intel GPU (XPU): separate venv
py -3.13 -m venv .venv-sam
.venv-sam\Scripts\python.exe -m pip install torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/xpu
.venv-sam\Scripts\python.exe -m pip install "transformers==5.26.0" pillow numpy
.venv-sam\Scripts\python.exe -c "import torch; print(torch.xpu.is_available())"   # expect True
```

## Run everything

From the repo root, with the project venv's Python:

```powershell
.venv\Scripts\python.exe src/segmentation/run_after_gsplat.py `
  --dataset "data/raw/or_scene" --ply "outputs/or_scene.ply" `
  --data-factor 4 --normalize --sam-python .venv-sam/Scripts/python.exe --out outputs/seg_001
```

Use a new `--out` folder for every run. Leave out `--sam-python` to run SAM 3 on the CPU of the
project venv.

## Stages one by one

```powershell
.venv\Scripts\python.exe src/segmentation/export_views.py --dataset data/raw/or_scene --ply outputs/or_scene.ply --data-factor 4 --normalize --out outputs/seg_002/views
.venv-sam\Scripts\python.exe src/segmentation/segment_frames.py --views outputs/seg_002/views --out outputs/seg_002/masks --prompt "robotic arm"
.venv\Scripts\python.exe src/segmentation/label_splats.py --ply outputs/or_scene.ply --views outputs/seg_002/views --masks outputs/seg_002/masks --out outputs/seg_002/result
```

- **export_views.py** reads the COLMAP binaries with numpy (`colmap_io.py`) and repeats the
  geometry of gsplat v1.5.3's COLMAP loader: sort by name, scale K by the data factor and the
  loaded image size, undistort with OpenCV (crop to the ROI), and normalize the world
  (similarity from cameras, principal axes, upside-down fix). The poses then match the PLY.
  It prints an **alignment check**: the share of cameras inside the splat's box. Below 50 %
  means a wrong `--normalize`/`--data-factor` or a different COLMAP run.
- **segment_frames.py** picks `--device auto` (CUDA, then XPU, then CPU), bfloat16 on a GPU and
  float32 on the CPU. If the GPU fails on the first frame it continues on CPU. By default it
  scans 32 frames spread along the sequence (`--max-frames 0` = all). It prints the time per
  frame. Masks are the union of all instances matching the prompt.
- **label_splats.py** uses at most 16 views spread by position and direction. Per view, it builds
  a 320-pixel-wide CPU depth buffer: Gaussians are composited front to back as discs with a
  Gaussian falloff, and the depth where the alpha reaches 0.5 is the surface. A Gaussian centre
  votes only if its depth is within 4 % of that surface. It is labelled when seen in >= 3 views
  with >= 70 % inside the mask. This approximates gsplat's depth render, mostly at edges.
  `check_*.jpg` shows the masked frame next to the depth-buffer colours: outlines should match.
  Options: `--help` (`--depth-width`, `--splat-sigma`, `--max-radius`, `--depth-tolerance`).

## Outputs for Unity

- `result/<ply name>_<prompt>.ply`: the same PLY with the object painted red (only the largest
  connected group is kept, which drops look-alikes elsewhere in the room; `--cluster-voxel 0` keeps all). Load it with the same
  transform as the original.
- `result/geometry.json`: `status` (`detected`, `insufficient_views`, `insufficient_agreement`),
  counts, `robot_median_xyz` (PLY coordinates, for a marker).
- `result/labels.npy`: 1 = object, 0 = not confirmed; index = row of the original PLY.

## Highlights in the Unity viewer

Bundle one or more results (they must come from the same PLY) and point Unity at the folder:

```powershell
.venv\Scripts\python.exe src/segmentation/export_highlights.py --ply data/raw/sala/results/ply/point_cloud_6999.ply `
  --result outputs/seg_sala/result:robot_arm outputs/seg_sala/result_whitebox:white_box outputs/seg_sala/result_mri:ct_scanner `
  --out outputs/seg_sala/highlights
```

In `SplatConfig.asset`: `sourcePath` = the **original** PLY, `highlightManifestPath` = the folder.
F2 shows one switch per object; the JSON command is `set_highlight {"object":"robot_arm","enabled":true}`.
Each object is also a registry object (box from its Gaussians), so `highlight_object` and the
measurement commands accept its id or prompt.

## Distance from a known point

```python
from pathlib import Path
import numpy as np
from scene_io import columns, digest, load_json, vertices

def nearest_robot_point(ply_path, result_dir, query_xyz):
    ply_path, result_dir = Path(ply_path), Path(result_dir)
    meta = load_json(result_dir / "geometry.json")
    if meta["ply_sha256"] != digest(ply_path):
        raise ValueError("The labels belong to another PLY")
    if meta["status"] != "detected":
        return None
    xyz = columns(vertices(ply_path), ("x", "y", "z"))
    robot = xyz[np.load(result_dir / "labels.npy") == 1]
    distances = np.linalg.norm(robot - np.asarray(query_xyz), axis=1)
    i = int(distances.argmin())
    scale = meta["meters_per_unit"]
    return dict(point=robot[i].tolist(), scene_units=float(distances[i]),
                meters=float(distances[i]) * scale if scale is not None else None)
```

`--meters-per-unit` = real length of a reference / the same length in PLY units. Distances use
Gaussian centres, so they are approximate.
