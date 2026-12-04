# Digital OR

**Turning a real operating room into an interactive, realistic 3D environment.**

This project is our entry for the hackathon challenge *"The Digital OR"*. The goal is to build a
realistic digital 3D representation of an operating room (OR) from multi-angle video recordings or
point-cloud data, using modern reconstruction methods such as 3D Gaussian Splatting (3DGS), and to
visualize the position of a medical robot inside that environment. Such a digital twin of the OR
can support planning of robot placement, staff training, and communication between engineers and
clinicians.

## Challenge details

| | |
|---|---|
| **Title** | The Digital OR |
| **Keywords** | 3D Reconstruction, Gaussian Splatting, Medical Robotics |
| **Question** | How can we transform a real operating room into an interactive, realistic 3D environment? |
| **Challenge partner** | BEC Medical GmbH |
| **Mentor** | Iryna Repinetska |
| **Provided** | A workstation and 3D glasses if needed. Participants bring their own laptops; CUDA-compatible (NVIDIA) hardware is beneficial. |
| **Deliverable** | A realistic, interactive 3D reconstruction of an operating room built from multi-angle video or point-cloud data, plus a way to visualize a robot's position within it. |

## Proposed approach

```
  +---------------------------+
  | Multi-angle video         |        +---------------------------+
  | (data/raw/*.mp4)          |        | Point cloud               |
  +-------------+-------------+        | (data/raw/*.ply / *.pcd)  |
                |                      +-------------+-------------+
                v                                    |
  +---------------------------+                      |
  | 1. Frame extraction       |  ingest.py           |
  |    (OpenCV / ffmpeg)      |                      |
  +-------------+-------------+                      |
                v                                    |
  +---------------------------+                      |
  | 2. Camera poses via SfM   |  reconstruction.py   |
  |    (COLMAP)               |                      |
  +-------------+-------------+                      |
                v                                    |
  +---------------------------+                      |
  | 3. 3D Gaussian Splatting  |  reconstruction.py   |
  |    training (gsplat)      |  <-------------------+  (point cloud as init / fallback)
  +-------------+-------------+
                v
  +---------------------------+
  | 4. Interactive viewer     |  viewer.py
  |    (viser, web-based)     |
  +-------------+-------------+
                v
  +---------------------------+
  | 5. Robot pose overlay     |  robot.py
  |    (mesh / URDF in scene) |
  +---------------------------+
```

**Alternatives to evaluate**

- **Point-cloud meshing** (Poisson or ball-pivoting in Open3D): simpler and works without a GPU,
  but looks less photorealistic.
- **NeRF (Neural Radiance Field)**, e.g. via nerfstudio: high quality, but slower to train and to
  render than 3DGS.
- **Raw point-cloud display**: the fastest fallback for the demo if training is not ready.
- **Hosted splat tools** (e.g. Postshot or Polycam) to get a reference splat quickly and compare
  with our own pipeline.

## Setup

### Requirements

- Python 3.10 or newer (developed with Python 3.13).
- Optional: an NVIDIA GPU with a recent driver for CUDA-accelerated Gaussian Splatting training.

### Create and activate the virtual environment

Linux / macOS:

```bash
cd digital-or
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m ipykernel install --user --name digital-or --display-name "digital-or"
```

Windows (PowerShell):

```powershell
cd digital-or
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m ipykernel install --user --name digital-or --display-name "digital-or"
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### GPU notes

- `requirements.txt` was frozen on a machine **without an NVIDIA GPU**, so it pins the
  **CPU build** of PyTorch. On a machine with an NVIDIA GPU, install the CUDA build first
  (pick your OS and CUDA version at <https://pytorch.org/get-started/locally/>), for example:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
  ```
  Then verify with `python -c "import torch; print(torch.cuda.is_available())"`.
- `gsplat` (the Gaussian Splatting rasterizer) needs CUDA. Its kernels compile on first use, so
  you also need the CUDA Toolkit (`nvcc`) and, on Windows, the Visual Studio C++ Build Tools.
  On a CPU-only laptop, plan to train on the provided workstation and only view results locally.

### System dependencies

These are not installed by pip:

| Tool | Purpose | Install |
|---|---|---|
| **COLMAP** | Camera poses (Structure from Motion) | <https://colmap.github.io/install.html> (Windows: prebuilt release zip; Linux: `apt install colmap`; macOS: `brew install colmap`) |
| ffmpeg | Frame extraction from videos | <https://ffmpeg.org/download.html> |
| git | Version control | <https://git-scm.com/downloads> |
| NVIDIA driver + CUDA Toolkit | GPU training (`nvidia-smi`, `nvcc`) | <https://developer.nvidia.com/cuda-downloads> |

> **COLMAP is currently missing on the development laptop.** Install it (or use the workstation)
> before running stage 2.

## Project structure

```
digital-or/
├── README.md
├── pyproject.toml          # package metadata, pytest and ruff config
├── requirements.txt        # pinned environment (pip freeze)
├── data/
│   ├── raw/                # input videos, point clouds (not committed)
│   └── processed/          # extracted frames, COLMAP workspaces (not committed)
├── outputs/                # splats, renders, demo screenshots (not committed)
├── src/digital_or/
│   ├── config.py           # paths and parameters
│   ├── ingest.py           # video -> frames
│   ├── reconstruction.py   # SfM (COLMAP) + Gaussian Splatting wrapper
│   ├── robot.py            # robot pose and overlay
│   └── viewer.py           # interactive 3D viewer
├── scripts/                # CLI entry points, one per pipeline stage
├── notebooks/
│   └── 00_exploration.ipynb
├── docs/                   # notes, diagrams, pitch material
└── tests/
    └── test_smoke.py
```

## Quickstart

Run everything from the `digital-or/` folder with the venv activated. All stages are placeholders
for now.

| Stage | Command | Status |
|---|---|---|
| 1. Extract frames | `python scripts/extract_frames.py` | TODO |
| 2. Camera poses (COLMAP) | `python scripts/run_sfm.py` | TODO |
| 3. Train Gaussian Splatting | `python scripts/train_splats.py` | TODO |
| 4. Interactive viewer | `python scripts/view_scene.py` | TODO |
| 5. Robot overlay | `python scripts/overlay_robot.py` | TODO |

Checks:

```bash
pytest
ruff check .
```

## Roadmap

**MVP (minimum viable product)**

- [ ] Get the organizers' data into `data/raw/` and inspect it in the notebook
- [ ] Extract sharp frames from the multi-angle videos
- [ ] Recover camera poses with COLMAP
- [ ] Train a first Gaussian Splatting model of the OR (on the workstation GPU)
- [ ] Show the scene in the viser web viewer
- [ ] Place a simple robot model at a fixed pose in the scene

**Stretch goals**

- [ ] Robot pose controls in the viewer (sliders, or poses loaded from a file)
- [ ] Register the robot to the scene from markers or known reference points
- [ ] Real-world scale and units (metres) for the reconstruction
- [ ] Compare 3DGS with point-cloud meshing and NeRF (quality vs. training time)
- [ ] Stereo / VR view with the provided 3D glasses
- [ ] Collision or reachability check between the robot and the OR equipment
- [ ] Polished demo: camera fly-through video and screenshots in `outputs/`

## Team

| Name | Role | Contact |
|---|---|---|
| TODO | TODO | TODO |
| TODO | TODO | TODO |
| TODO | TODO | TODO |

## Acknowledgements

- **BEC Medical GmbH** for the challenge, and **Iryna Repinetska** for mentoring.
- The hackathon organizers for the workstation, 3D glasses and data.
- Open-source tools this project builds on: COLMAP, gsplat, viser, Open3D, PyTorch.
