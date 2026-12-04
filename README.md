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

## What it does

Drop a phone video of the room into the app and type the objects to find
(`robotic arm, white box`). One pipeline turns it into a 3D Gaussian Splatting (3DGS) scene in
meters, removes floaters, finds the objects with SAM 3 (Segment Anything Model 3), and opens the
Unity viewer: walk through the room (WASD), measure distances, show the objects highlighted, and
play the "gap between two objects" sequence (T). Demo only: not a validated measurement or
safety system.

```
video + objects ─► Unity start menu ─► scripts/run_pipeline.py
   1. frames, COLMAP, ArUco metric scale, depth, gsplat training   (WSL2 + NVIDIA GPU,
                                                                      src/virtual_or_pipeline)
   2. delete-only cleanup                                           (tools/splat_cleanup)
   3. SAM 3 per object, masks lifted onto the Gaussians             (src/segmentation)
   4. highlight set ─► Unity viewer (unity/): navigate, measure, highlights, gap sequence
```

**Full setup, use and troubleshooting: [docs/PIPELINE.md](docs/PIPELINE.md).**

## Repository layout

| path | what |
|---|---|
| `scripts/run_pipeline.py` | the one-click pipeline (video + objects .txt -> scene + highlights) |
| `src/virtual_or_pipeline/` | teammate pipeline: video -> COLMAP -> ArUco -> depth -> gsplat (Linux, pixi, CUDA); its own `requirements.txt` explains it |
| `tools/splat_cleanup/` | delete-only splat cleanup (CPU route used by the pipeline; SplatTransform route for experiments) |
| `src/segmentation/` | SAM 3 on the training frames, labels per Gaussian, Unity highlight sets |
| `unity/` | the Unity app: start menu, viewer, measurement, highlights (its own `CLAUDE.md`) |
| `tools/difix_remote/` | NVIDIA Difix experiments on a remote workstation (not in the pipeline; non-commercial license) |
| `scripts/clean_splat.py` | older standalone splat filter |
| `data/`, `outputs/` | local datasets and results (git-ignored); runs go to `outputs/runs/` |
| `docs/` | pipeline guide |

## Quick start

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# one-time GPU setup in WSL2 and the SAM 3 environment: docs/PIPELINE.md
.venv\Scripts\python.exe scripts\run_pipeline.py --video room.mov --prompt-text "robotic arm, white box" --dry-run
```

Or open `unity/` in Unity 6000.6.3f1 and press Play in `Assets/DigitalOR/Scenes/StartMenu.unity`.

Checks: `.venv\Scripts\python.exe -m pytest` and `.venv\Scripts\ruff.exe check .`

## Results on our operating room (2026-12-04)

431 frames, 15 cm ArUco markers, 1.4 million Gaussians in meters. Retraining the cleaned splat to
30,000 steps at full resolution: 30.4 dB PSNR on held-out photos (23.8 dB before). SAM 3 found the
robot arm, the white box, the CT patient table (prompt "surgical table=0.3") and the blue cart;
the gap between the two tables measured in the viewer: 1.02 m +- 0.02 m (scale error assumed 1 %,
approximate).

## Team

| Name | Role | Contact |
|---|---|---|
| TODO | TODO | TODO |
| TODO | TODO | TODO |
| TODO | TODO | TODO |

## Acknowledgements

- **BEC Medical GmbH** for the challenge, and **Iryna Repinetska** for mentoring.
- The hackathon organizers for the workstation, 3D glasses and data.
- Open-source tools this project builds on: COLMAP, gsplat, pixi, Depth Anything V2, SAM 3,
  SplatTransform, aras-p UnityGaussianSplatting, PyTorch.
