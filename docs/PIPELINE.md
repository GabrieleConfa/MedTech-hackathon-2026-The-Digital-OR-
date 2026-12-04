# Video to Unity scene: the one-click pipeline

From a phone video of a room and a list of objects ("robotic arm, white box") to a
navigable, measurable 3D scene in the Unity app, with the objects highlighted.
This is a demo, not a validated measurement or safety system.

```
 Unity start menu ── video (.mp4/.mov) + objects text
        │  starts scripts/run_pipeline.py (Windows, project .venv)
        ▼
 1. reconstruction  ── WSL2 (Linux, NVIDIA GPU) ── src/virtual_or_pipeline (teammate pipeline)
      sharpest frames → COLMAP → upright scene → ArUco metric scale → uniform exposure,
      depth maps (Depth Anything V2) → gsplat MCMC training (30,000 steps, in-training cleanup)
 2. copy back       ── images/, sparse/0, the PLY and reports → outputs/runs/<run>/recon
 3. cleanup         ── tools/splat_cleanup/clean_cpu.py, preset "gentle" (delete-only)
 4. segmentation    ── src/segmentation: SAM 3 per object on the training frames, masks lifted
                       onto the Gaussians of the cleaned splat
 5. highlights      ── one highlight set for Unity (highlights.json + one .labels per object)
 6. result.json     ── Unity opens the viewer with the cleaned PLY and its highlights
```

Every run gets its own folder `outputs/runs/<video>_<date_time>/` (never overwritten):

| path | what |
|---|---|
| `pipeline.log` | the whole log of the run |
| `recon/` | training images, COLMAP model (`sparse/0`), trained PLY, `aruco.txt`, `summary.txt`, diagnostics report |
| `cleanup/scene_clean.ply` | **the scene Unity loads** (+ `result.json`, `kept_indices.npy`) |
| `segmentation/` | exported views, SAM 3 masks and the labelling result per object |
| `highlights/` | the highlight set Unity loads |
| `result.json` | paths, metric yes/no, objects found and not found |

## One-time setup

### A. Windows PC with an NVIDIA GPU: WSL2 for the reconstruction

The teammate pipeline runs only on Linux x86_64 with an NVIDIA GPU (8 GB or more; details in
`src/virtual_or_pipeline/requirements.txt`).

1. Current NVIDIA Windows driver (575 or newer). WSL2 uses the Windows driver; do **not**
   install a Linux NVIDIA driver inside WSL.
2. PowerShell as administrator: `wsl --install -d Ubuntu`, reboot, create the Linux user.
3. In the Ubuntu terminal, check the GPU: `nvidia-smi`.
4. Install pixi and curl: `sudo apt install curl`, then
   `curl -fsSL https://pixi.sh/install.sh | sh`, and reopen the terminal.
5. Clone the repository **inside the Linux file system** (the Windows drive under `/mnt/c` is
   much slower for COLMAP and training, and the 14 GB pixi environment):
   ```bash
   git clone <repo-url> ~/digital-or
   cd ~/digital-or/src/virtual_or_pipeline
   ./setup.sh            # 20-40 min, ~16 GB; "./setup.sh small" for the Apache-licensed depth model
   ```
6. In the Unity start menu, Settings, set "virtual_or_pipeline inside WSL" to
   `/home/<you>/digital-or/src/virtual_or_pipeline` (or pass `--wsl-pipeline-dir`).
   Empty = the Windows copy of the repo through `/mnt/c` (works, but slower).

HDR videos (iPhone) are tone-mapped with Vulkan, which WSL usually does not have: record with
HDR off (the teammate's advice anyway).

### B. Windows side: Python for the other stages

From the repo root in PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

SAM 3 needs PyTorch and `transformers` (tested with 5.26.0) in a second environment:

```powershell
py -3.13 -m venv .venv-sam
# a CUDA build of PyTorch for this PC: pick the command at https://pytorch.org/get-started/locally/
.venv-sam\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/<cuda-tag>
.venv-sam\Scripts\python.exe -m pip install "transformers==5.26.0" pillow numpy
```

SAM 3 weights in Hugging Face format go into `models/sam3/` (git-ignored; see
`src/segmentation/README.md`). Without a GPU, SAM 3 also runs on the CPU (slowly).

### C. Unity

Open the `unity/` folder of the repository with Unity 6000.6.3f1 (Unity Hub, "Add project from
disk"). The first scene is `Assets/DigitalOR/Scenes/StartMenu.unity`; press Play.
The start menu finds the repository and the two Python environments by itself ("Settings" shows
and changes the paths). Nothing in the project depends on where the repository is: no absolute
paths are stored, runs are found under `outputs/runs/` of the repository.

**Windows app to share:** File > Build Profiles > Windows, build into `unity/Builds/` (git-ignored)
of the clone, so the app finds the repository by walking up from its own folder. A build kept
anywhere else finds it through the environment variable `DIGITAL_OR_REPO` (the repository
folder), or through Settings in the start menu (saved per user). The app needs the repository
next to it: the pipeline is Python, not part of the build. Drag and drop works in the built app.

## Use

### From the Unity app

1. Drop the video on the window (built Windows app) or use **Browse...** (also in the Editor).
2. Write the objects, separated by commas: `robotic arm, white box, surgical table=0.3`.
   `=0.3` lowers that object's detection threshold (default 0.5) when SAM 3 does not find it.
3. ArUco markers in the room: tick the box and give the side of the black square in cm (our OR:
   15). Without markers the scene has no scale: calibrate in the viewer (C) before measuring.
4. **Start**. The log shows every stage; **Cancel** stops the run (also inside WSL).
5. When the PLY is ready the viewer opens: WASD + right mouse to move, M measure, F2 highlights,
   T table gap sequence, F3 hide the HUD, F10 back to the start menu, F1 all keys.

"Existing reconstruction (SAM 3 only)" reruns cleanup, SAM 3 and highlights on a finished
reconstruction (e.g. with other objects) without the GPU part; "Previous results" reopens a run.

### From a terminal

```powershell
.venv\Scripts\python.exe scripts\run_pipeline.py --video room.mov --prompts objects.txt --aruco 15 `
    --sam-python .venv-sam\Scripts\python.exe --wsl-pipeline-dir /home/<you>/digital-or/src/virtual_or_pipeline
.venv\Scripts\python.exe scripts\run_pipeline.py --video room.mov --prompts objects.txt --dry-run   # print every command
.venv\Scripts\python.exe scripts\run_pipeline.py --from-dataset data\sala_final_v1 --prompts objects.txt
```

`--help` lists every option. The reconstruction defaults are the teammate's operating-room
recipe (`--max-side 1920 --candidates 5 --min-sharpness 0.3 --saturated-weight 1
--cap-max 1500000`) with 30,000 training steps, our best-quality setting (retraining the
cleaned splat to 30,000 steps at full resolution gave 30.4 dB held-out PSNR against 23.8 dB).
`--fps auto` keeps about 350 frames. On Linux with the pipeline installed (`--backend local`)
the same script runs without WSL.

## Checks

```powershell
.venv\Scripts\python.exe -m pytest      # includes tests/test_run_pipeline.py (dry run, quoting, cancel)
.venv\Scripts\ruff.exe check .
```

What was verified without CUDA (2026-12-04): the dry run of the whole chain (commands, WSL
quoting, paths), and stages 3-6 for real on the existing reconstruction `data/sala_final_v1`
(cleanup, SAM 3 on the Intel GPU, labelling, highlights), started from the Unity start menu with
live progress and Cancel, and the viewer opening the result (cleaned PLY, highlights, meters, T gap
sequence). The Windows-only drop and file-dialog code compiles in a Windows player build.
**Not run:** the WSL2 reconstruction itself (no NVIDIA GPU on the development laptop) and drag and
drop in a built app; watch the first real run (`pipeline.log` in the run folder).

## Troubleshooting

| problem | what to do |
|---|---|
| "WSL2 is not installed" | step A.2 |
| `pixi: command not found` in the log | install pixi inside WSL (A.4); the script adds `~/.pixi/bin` to PATH |
| "the gsplat scripts are missing" | run `./setup.sh` in `virtual_or_pipeline` (inside WSL) |
| CUDA out of memory | lower `--cap-max` (e.g. 1000000) or `--max-side` |
| COLMAP registers few frames | it is the video: see section 4 of `virtual_or_pipeline/requirements.txt` |
| an object is "not found" | another wording, or a lower threshold (`white box=0.3`) |
| SAM 3 python not found | Settings in the start menu, or `--sam-python` |

## Licenses

Depth Anything V2 "large" (default) and SAM 3 have their own licenses (Depth Anything large:
CC BY-NC 4.0, non-commercial; `--depth small` is Apache 2.0). gsplat: Apache 2.0. COLMAP: BSD.
The NVIDIA Difix experiments (`tools/difix_remote`) are not part of this pipeline.
