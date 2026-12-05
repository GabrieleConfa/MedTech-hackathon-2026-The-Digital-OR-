# v2 "processed" pipeline: changes and parameters

The v2 removes the **clouds in the middle of the room** and the **errors on images
with different exposure** that showed up in our `camera_v3` test (v1). It keeps the
parts of v1 that worked unchanged: COLMAP, upright scene and diagnostics. The v1
entry script was removed; its shared functions live on in `tools/pipeline.py`.

This file is the reference to **tune the parameters run after run**: at the bottom
there is the [log of our runs](#log-of-our-runs).

## How to run it

```bash
# once: Depth Anything V2 code and weights in third_party/ (~1.3 GB; ./setup.sh already does it)
./tools/v2/download_depth.sh large

# from the video (everything: frames, COLMAP, preprocessing, training, cleanup, diagnostics)
./pipeline_v2_processed.sh videos/room.mp4 20000 3

# reusing frames and COLMAP of a previous run (v1 or v2): to try parameters
./pipeline_v2_processed.sh data/room_v2 7000 --saturated-weight 0.5 --depth-lambda 0.1
```

- Every run creates a new folder `data/<name>_v2` (then `_v2_2`, `_v2_3`…).
- With a folder as source, the frames are linked (hard links, no extra space) and
  COLMAP is copied. If the source already has depth maps computed with the same
  parameters, they are reused too.
- `--stop-after frames|colmap|pre` stops the pipeline after that step (e.g. to look
  at the chosen frames before running COLMAP).
- Help with all the options: `./pipeline_v2_processed.sh -h`.
- At the end it prints the summary and the problems found by the diagnostics. All
  the parameters used are saved in `data/<run>/params_v2.json`.

## Why: what the diagnostics of camera_v3 (v1) said

| Observed | Numbers | Cause |
|---|---|---|
| Images rendered badly | img_0121 24.1 dB, img_0120 25.8 dB, img_0122 26.2 dB (mean 34.4) | Automatic exposure drops by 23% in 3 frames. The render is brighter than the real image |
| Brightness along the video | from 83 to 128 and back to 87 | Exposure not locked. The diagnostics did not flag it, because it only checks jumps above 15% between nearby images |
| Visible giant Gaussians | 3,145 (6.3%); 99% flat and 74% more than 0.5 units from any COLMAP point, even beyond ceiling and floor | White walls and ceiling: COLMAP has no points there, so no constraint on the geometry |
| Almost transparent Gaussians | 79% below opacity 0.05 | Haze that compensates for inconsistent images |
| Classic floaters (in front of surfaces, stuck to the cameras) | 0.1–0.2%, stuck to the cameras 0% | Not the main problem |
| The training loss is low | Evaluation PSNR 34.4 | The evaluation images are on the same path: the clouds only show up off the path, and there no metric measures them |

## The changes

| # | Stage | What v2 does | Against what | Parameters (default) |
|---|---|---|---|---|
| 1 | Frames | Decodes 3 candidate frames for every kept frame and keeps the sharpest; drops duplicates (camera standing still) | Blurry images, almost identical frames | `--candidates 3`, `--duplicate-threshold 1.5` |
| 1b | Frames | **HDR video** (iPhone HLG/Dolby Vision, PQ): converted to SDR with libplacebo (GPU) and a **fixed** curve, without per-frame peak measurement and without Dolby Vision dynamic metadata, which would change the look like automatic exposure | Wrong colors, changing exposure | automatic if the video is HDR (needs Vulkan) |
| 1c | Frames | **`--min-sharpness`**: drops the kept frames with sharpness below this fraction of the median (blurry, covered camera), then renumbers | Blurry frames in fast videos | `--min-sharpness 0` (off; `0.3` for fast videos) |
| 2 | Frames | Full video resolution (4K if the video is 4K) instead of 1600 px | Detail | `--max-side 0` (= no limit) |
| 2a | Scene | **`--aruco SIDE_CM`**: 4×4 ArUco markers in the room. The corners of every marker are triangulated with the COLMAP poses, then: scale from the true sides; floor (lowest horizontal markers) at Y = 0; origin at the center of marker `--aruco-origin` (default 0); X and Z aligned to the walls as before. It is applied to the COLMAP model **before** depth and training, so the `.ply` comes out in meters. The report `aruco.txt` has the measured side of every marker, the height of the markers (the floor ones must be at ~0 cm) and the distances between markers to check with a tape measure. The previous model stays in `sparse_before_aruco/`. Depth maps are reused only if the poses match | Scale in meters; the same coordinates at every reconstruction with the markers | `--aruco 15` (our markers: 15 cm) |
| 2b | COLMAP | **`--exclude`**: removes the frames with wrong poses from the COLMAP model (`colmap image_deleter`); the full model stays in `sparse_with_excluded/`. The diagnostics point at the suspicious frames ("Longest / median step") | Ghosts from wrong poses | `--exclude 85 86 87` |
| 3 | COLMAP | `exhaustive_matcher` up to 500 frames (300 before) | More frames without losing the loop closure | `--matcher auto` |
| 4 | Scene | Without `--aruco`: no metric scale, Y up as before | — | — |
| 5 | Preprocessing | **Uniform exposure and white balance**: gain per image and per channel, estimated from the COLMAP points seen by several images (in linear light) | Brighter or darker images = haze and badly rendered images | `--photometry channels` (`exposure` = exposure only, `off`) |
| 6 | Preprocessing | **Weights for saturated pixels** (lamp and halo): they count less in the loss | The lamp changes look with the exposure | `--saturation-threshold 250`, `--saturated-weight 0.2`, `--saturated-dilate 0.01` |
| 7 | Preprocessing | **Depth per image** with Depth Anything V2, brought to the COLMAP scale with its points; object edges excluded | White walls and ceiling without constraints = giant Gaussians and clouds | `--depth large`, `--depth-input 518`, `--depth-max-error 0.15`, `--depth-edges 0.05` |
| 8 | Training | **Depth loss**: COLMAP points + 20,000 pixels with depth per image at every step. Off in the first 500 steps (5% if fewer), then it ramps up to the full value over another 500. Fixes a gsplat NaN on pixels not yet covered | As above | `--depth-lambda 0.05`, `--depth-samples 20000` |
| 9 | Training | Bilateral grid (per-image color correction during training only): **available but off**. On camera_v3 it cost 5.6 dB (31.2 against 36.9) because the "average" colors of the splat no longer match the images; change 5 is enough | Exposure differences left after change 5 | `--bilateral-grid` to turn it on |
| 10 | Training | **Random background**: where the splat is not opaque a random color shows, so haze costs | Semi-transparent areas | `--no-random-bkgd` to turn it off |
| 11 | Training | **Maximum radius** of the Gaussians and **no needles** | Giant Gaussians, streaks | `--sigma-max 0.03` (fraction of the scene diagonal), `--aniso-max 10` |
| 12 | Training | Recommended steps: 7000 for tests, **15,000–20,000** for the final version | In v1 the evaluation was still improving at the end (+0.56 dB in the last 20%) | `STEPS` argument |
| 13 | Cleanup | **Automatic cleanup at 85% of the steps**; then training goes on normally and mcmc fills any holes. Criteria below | Floaters in empty space, stuff outside the room | `--cleanup-at 0.85` (0 = never) |
| 14 | Check | **360° turn** from the camera position closest to the center of the path (the mean of the positions can fall inside an object, e.g. the bed) (down, straight, up) before the cleanup and at the end | The clouds off the path, which the PSNR does not see | in `results/renders/` |
| 14b | GPU | **`--gpu-load`**: after every step training waits, so the GPU works only for that fraction of the time. Lower average power and less heat, longer training. Measured on our laptop (5000 steps): at full load 60 W average and temperature rising to 82 °C in 3.5 minutes; with `0.6` 48 W average, it stops at 72–74 °C (max 76), time ×1.4. No thermal slowdown in either case (the GPU slows down by itself at 87 °C). The log `log_gpu.csv` (temperature, power, slowdowns every 5 s) is always written, with the maxima in the summary | Laptop running hot | `--gpu-load 1` |
| 15 | Check | Diagnostics `--gpu` run automatically at the end | — | `--no-diagnostics` |

### Cleanup criteria (13)

A Gaussian is removed if **at least one** criterion holds:

| Criterion | Rule | Parameter (default) | Off with |
|---|---|---|---|
| opacity | opacity below the threshold | `--min-opacity 0.005` | `0` |
| contribution | in no training image it weighs at least this many pixels | `--min-contribution 0` (off; to try `1`) | `0` |
| bbox | outside the box of the room (depth of all images, 0.5–99.5 percentiles) plus the margin | `--bbox-margin 0.05` (fraction of the size) | negative |
| empty | closer to the camera than the surface (by `--empty-margin`) in at least `--empty-fraction` of the images that see it (minimum 3). Opaque Gaussians (> 0.5) smaller than 1% of the scene are protected: thin objects that the estimated depth does not see | `--empty-margin 0.15`, `--empty-fraction 0.6`, `--protect 0.01` | `--empty-fraction 0` |

**The defaults are cautious on purpose.** In a test (2000 steps) we had
`--min-opacity 0.02` and `--min-contribution 1`, with mcmc stopped after the
cleanup. They removed 28% of the Gaussians and the PSNR dropped by 0.8 dB. In the
360° turn a blotch appeared on the wall above the bed: the removed Gaussians are not
visible in the training images, but they fill the walls seen from the center of the
room. Stronger thresholds should be tried with `tools/v2/cleanup.py` on the `.ply`,
looking at the turn before and after.

The "empty" criterion only works with the depth maps. Without them (`--depth off`),
the room box is computed from the COLMAP points with a margin of at least 15%.

**Trying different thresholds without training again**: the same cleanup runs on a
`.ply`. It writes a new `.ply` and the 360° turn before and after:

```bash
pixi run -e gpu --frozen python tools/v2/cleanup.py data/<run> data/<run>/results/ply/point_cloud_19999.ply \
    --min-opacity 0.05 --empty-fraction 0.5 --output data/<run>/results/ply/test_thresholds.ply
```

## What is in the folder of a v2 run

```
data/<run>_v2/
├── images_raw/          original frames (COLMAP uses them)
├── images/              frames with uniform exposure (gsplat uses them)
├── weights/             weights of the saturated pixels (PNG, only for the images that have them)
├── depth/               depth per image (.npy) + alignment.csv + params.json
├── selected_frames.csv  for every group of candidates: frame kept, second, sharpness
├── photometry.csv       correction of every image, in stops per channel
├── params_v2.json       all the parameters of the run and the times
├── summary.txt
├── results/
│   ├── ply/point_cloud_<STEPS-1>.ply   the splat
│   ├── stats/cleanup.json              how many Gaussians every criterion removed
│   └── renders/turn360_before_cleanup.jpg, turn360_final.jpg
└── diagnostics/
```

## How to read the v2 results

- **The v2 PSNR is not 1:1 comparable with v1**: v2 compares the renders with the
  images with uniform exposure, v1 with the original ones. More useful for the
  comparison are the **worst image** (5b), the SSIM and the 360° turn. With
  `--bilateral-grid` the evaluation also prints `CC_PSNR` (PSNR after a color correction).
- **The clouds are judged from the 360° turn** (`turn360_before_cleanup.jpg` against
  `turn360_final.jpg`, and against the previous run) and from section 6 of the
  diagnostics (giant, almost transparent Gaussians).
- **Worst rendered images** (section 5b of the diagnostics): in v1 they were
  img_0118–0123 below 29 dB. With v2 they should come back close to the mean.
- The exposure correction is in `photometry.csv`. Above ±1 stop in small areas,
  look at the images: it can be a reflection, not the exposure.
- The depth maps are checked in `depth/alignment.csv`. The median relative error
  should stay below 10%. If many images are rejected, raise `--depth-max-error`,
  or give the network more detail with `--depth-input 756`.

## Where to start tuning

| If you see… | Try |
|---|---|
| Still clouds in front of walls and ceiling | `--depth-lambda 0.1` or `0.2` |
| "Wavy" walls or flattened details | `--depth-lambda 0.02` |
| Dark halo around the lamp | `--saturated-weight 0.5` or `1` |
| Very white and bright room: many pixels at 250 (`photometry.csv`, column `saturated_pixels_pct` above 1% in many images) | `--saturated-weight 1`, otherwise whole walls weigh less and lose their depth. We used it for the operating room |
| Different colors between areas of the room | `--photometry exposure` (exposure only) |
| Still light haze in the 360° turn | first `tools/v2/cleanup.py` on the `.ply` with `--min-opacity 0.02` or `0.05`; if the "after" turn is better and without holes, the same threshold in the pipeline. Then `--empty-fraction 0.5` |
| Thin objects gone after the cleanup | `--empty-fraction 0.8` or `--protect 0.02`; see `cleanup.json` to know which criterion |
| Walls made of many small blotches | `--sigma-max 0.05` |
| GPU out of memory (4K) | `--max-side 1920` or `--cap-max 500000` |

Change **one parameter at a time** starting from `data/<run>` (frames and COLMAP
reused), with 7000 steps. Only at the end the 15,000–20,000 step run.

## Notes

- **Depth Anything V2: licenses.** The `small` model is Apache 2.0. `base` and
  `large` (the default) are CC BY-NC 4.0, i.e. non-commercial use only. For
  commercial use: `--depth small`.
- Weights and cleanup enter gsplat's training without changing its code:
  `tools/v2/train_v2.py` extends `tools/train.py` (curves) and `simple_trainer.py`
  like v1 does. It only works with `mcmc`, batch 1 and without `--patch-size`.
- The `.ply` has the same format as v1: Y up, no antialiasing; in meters only with `--aruco`.
- In the diagnostics these are **expected**:
  - "sim3.txt has scale 1" (✗) when running without `--aruco`;
  - a drop of the evaluation PSNR right after the cleanup, which section 5c may
    flag as "overfitting". Look at the curve in `training.png`: after the cleanup
    the PSNR must go back up.
- With fewer than 1000 steps gsplat names the statistics file `val_step0499.json`
  (zero-padded), so the summary has no "Quality" line; the diagnostics still find it.

## Open questions

**ArUco markers on the walls?** They would help COLMAP: more points on the white
walls, automatic scale and origin. But the poses are already good (224/224 images,
0.8 px error) and the clouds are born later, in training. The markers would also
end up in the splat as black-and-white squares. Our choice: **markers on the floor
and a few on the walls**, at known positions, for scale and origin. Against the
clouds on the walls, use the depth maps (7–8). If in the real room COLMAP loses
images on smooth surfaces, temporary tape or markers and a second video without them.

**4K, more frames, 20,000 steps?**
- 4K: more detail on textured surfaces, it does not remove the clouds. With 8 GB of
  GPU it must be tried. If it runs out of memory, `--max-side 1920` for the tests.
- More frames from the same path add little. What is needed is more *viewpoints*:
  different heights, the ceiling, the corners. v2 improves the quality of the frames
  instead (the sharpest of 3).
- 20,000 steps: yes for the final version. The time is about 3 times that of 7000.

**Filming the room** (see requirements.txt, section 4). The most important rules for v2:
- exposure and white balance **locked**, no HDR;
- landscape, 4K 30 fps;
- lights on before starting;
- a second loop at another height, also framing ceiling and corners.

## Next experiment: AI post-processing

**Worth trying: Difix3D (NVIDIA, CVPR 2025).**
- The Difix diffusion model cleans the views rendered from new viewpoints (clouds,
  blotches, poorly seen areas). The cleaned views go back into training as
  pseudo-images, so the improvement ends up in the `.ply`.
- The repository already has an example for gsplat (`examples/gsplat/simple_trainer_difix3d.py`).
- The "Difix3D+" mode, which cleans every frame while viewing the scene, is not
  needed: viewers render the splat in real time and the model is too slow
  (0.2 s per frame on an H100).

**How we would do it, in two steps:**
1. **Cheap test (~30 min):** Difix on the 360° turn images (`results/renders/turn360_*.jpg`)
   and on views from new heights, before and after, side by side. It tells right away
   whether it helps on a white room or makes things up.
2. **If it helps:** fine-tuning from the final checkpoint with the new views taken
   from reasonable positions: heights 1.0 and 2.0 m, looking up. Comparison on the
   360° turn and on the evaluation images.

**Limits:**
- **License:** `nvidia/difix` is for research and non-commercial use only. Its
  successor `nvidia/Fixer` has the NVIDIA Open Model License (commercial), but the
  requirements must be checked.
- **Memory:** it is based on Stable Diffusion Turbo. With 8 GB of GPU it must run
  at reduced resolution and not together with a heavy training.
- **It makes things up:** the model invents plausible content. For a digital twin
  where distances are measured it should be used to clean, not to fill areas never
  seen. The measurements (markers, objects) stay those of the reconstruction.
- **Installation:** in a separate, removable environment, not in the pixi environment.

**Other, safer AI ideas:**
- **Removing the markers from the splat**: inpainting (LaMa, Apache 2.0) of the
  marker squares in the images given to gsplat, after using them for the scale.
  They are on floor and uniform walls, so filling them is easy.
- **Estimated normals (e.g. DSINE)** in addition to depth: flatter walls and floor, fewer clouds.

## Log of our runs

One row per run. Run names are the original folder names (`casa` = a home room,
`sala` = the operating room); those folders are not included here. Hardware: RTX 5060
Laptop, 8 GB. "Changed" = parameters different from the defaults above.
PSNR/CC = evaluation PSNR / with color correction. Giants and needles = section 6 of
the diagnostics. Worst image = section 5b.

| Run | Source | Steps | Changed | PSNR / CC | SSIM | Giants | Needles | Worst image | Images 114–125 | Cleanup (removed) | Time | 360° turn / notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `casa/camera_v3` (v1) | `camera_v3_FHD.mp4` | 7000 | — (v1) | 34.4 / — | 0.947 | 6.29% | 13.5% | img_0121 24.1 dB | 30.5 | — | 5 min | reference. Ceiling blotchy when looking up |
| `camera_v3_v2_no_depth` (deleted) | `camera_v3` | 7000 | `--depth off`, bilateral grid on (it was the default then) | 31.2 / 33.0 | 0.940 | 0% | 3.0% | img_0001 28.7 dB | 31.3 | 71,510 of 430,174 | 10 min | "average" splat colors: −3.5 dB almost everywhere |
| **`casa/camera_v3_v2_no_bg`** | `camera_v3` | 7000 | `--depth off`, no bilateral grid (= current default) | **36.9** / — | **0.951** | **0%** | **3.0%** | img_0121 **35.1 dB** | **36.8** | 75,756 of 430,174 | 7 min | **best home run**. Ceiling still a bit blotchy (depth needed); dark halo around the lamp |
| `camera_v3_v2_no_photo` (deleted) | `camera_v3` | 7000 | `--depth off --photometry off`, bilateral grid on | 27.6 / 31.7 | 0.932 | 0% | 2.9% | img_0001 21.8 dB | 26.8 | 71,248 of 430,174 | 10 min | worst: the bilateral grid alone is not enough |
| **`sala`** (operating room) | `IMG_2457.MOV` (HDR, 1920×1080, 116 s) | 7000 | `--saturated-weight 1`, `fps=2` | 28.7 / — | 0.928 | 0% | 4.5% | img_0085 22.9 dB (wrong pose) | — | 70,248 of 475,800 (empty 5,692) | 18 min in total | 232/232 frames registered, but **85–87 with a wrong pose** (close-ups of the bed). Valid depth 214/232, error 5%. Exposure corrected ±0.6 stops |
| **`sala_v2`** (room, final) | `data/sala` | 20000 | `--saturated-weight 1 --exclude 85 86 87` | 30.8 / — | 0.945 | — | — | img_0164 23.7 dB (mean 32.1) | — | 78,538 of 1,000,000 (bbox 71,582, empty 6,252) | 26 min | LPIPS 0.143. Limit of 1,000,000 Gaussians reached at step 8000. Training − evaluation 1.9 dB. **Black area in the turn (columns 3–4): part of the room never filmed**, already there before the cleanup. The two ✗ of the diagnostics "229 images against 232" and "images in another model" are the expected effect of `--exclude` |
| **`sala_aruco_v2`** (room with markers, final) | `zunaira_aruco.MOV` (HDR, 190 s) → `data/sala_aruco` | 20000 | step 1 `fps 2 --candidates 5 --min-sharpness 0.3 --max-side 1920 --aruco 15 --stop-after pre`; step 2 `--saturated-weight 1 --gpu-load 0.6` | 30.5 / — | **0.954** | — | — | img_0121 24.9 dB | — | 40,930 of 1,000,000 | 39 min (+25 min step 1) | **In meters**: 6 markers out of 8, measured sides 14.8–15.1 cm, floor at Y = −0.3 cm, bed (marker 1) at 95 cm. Room about 8.2 × 5.2 m. 371/372 frames, no wrong pose. Best evaluation already at step 14,700 (30.59): **15,000 steps are enough**. GPU: max 82 °C, mean 77, no slowdown. No black area in the turn. The ⚠ "vertical 5.3°" and "longest step" of the diagnostics are normal here (phone tilt, fast walk checked) |
| **`sala_2468_v2`** (room, **best**) | `IMG_2468.MOV` (Action mode, HDR, 216 s) → `data/sala_2468` | 15000 | step 1 `fps 2 --candidates 5 --min-sharpness 0.3 --max-side 1920 --aruco 15 --stop-after pre`; step 2 `--saturated-weight 1 --gpu-load 0.5 --cap-max 1500000` | **31.6** / — | **0.959** | 0% | 3.4% | img_0417 24.3 dB | — | 101,129 of 1,500,000 | 39 min (+35 min step 1) | **LPIPS 0.109** (0.153 before). In meters: all 8 markers, floor from 3 markers at 0.0 cm. Distances between the wall markers equal to the previous run within 0.3% (scale verified by two independent reconstructions). Camera from 0.93 to 1.65 m, 20% of the frames looking up: ceiling and robotic arm well defined in the turn. GPU: max 78 °C, mean 73. Best evaluation at 12,000 (31.69) |
