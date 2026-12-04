# Diagnostics parameters

What `tools/diagnostics.py` measures, when a value is good and what to do when it is
not. Its purpose is to find out **in which stage** the reconstruction goes wrong:
images, COLMAP or gsplat. Both pipelines run it automatically at the end
(report in `data/<run>/diagnostics/report.txt`).

```bash
pixi run -e gpu --frozen python tools/diagnostics.py data/room           # everything it finds in the folder
pixi run -e gpu --frozen python tools/diagnostics.py data/room --gpu     # also renders every image with the splat
pixi run -e gpu --frozen python tools/diagnostics.py data/room --results data/room/results_30k   # a specific run
```

It also works halfway through: if `sparse/` or `results*/` are missing, it skips
those stages. `--gpu` needs the `gpu` environment and the `ckpts/` folder of the training.

## How to read the report

| Symbol | Meaning |
|---|---|
| ✓ | within the threshold |
| ⚠ | to be checked |
| ✗ | almost certainly a problem |
| · | information only, no threshold |

**Problems are solved from the top.** The final summary lists them in pipeline
order: blurry images → few features → images discarded by COLMAP → holes in the
splat. Tuning a gsplat threshold when the problem is the images is useless.

### From the symptom to the parameter

| What you see | Where to look |
|---|---|
| Holes or empty areas in the splat | 4. discarded images and their groups; 2. connected images |
| Splat blurry everywhere | 1. long side, blurry images; 5. PSNR, loss drop |
| Haze or floating blobs | 1. exposure jumps; 6. Gaussians stuck to the cameras; 5b/5c. training − evaluation difference |
| More steps do not help, or make it worse | 5c. best evaluation PSNR, growth of the difference (`training.png`) |
| Streaks and needles when moving | 2. pairs without parallax; 4. triangulation angle; 6. needle-like Gaussians |
| Good on the camera path, bad far from it | normal: the PSNR only measures views close to the path (see below) |
| Scene tilted or upside down in the viewer | 4. vertical |
| Wrong distances | 4. scale (sim3.txt); `aruco.txt` with `--aruco` |
| COLMAP registers few images | 1. sharpness; 2. features, connected images, unconnected groups |

### SNR and PSNR are not the same thing

- **SNR** (signal-to-noise ratio) is about **the input images**: how much noise
  there is compared with the brightness. Section 1 computes it.
- **PSNR** (peak signal-to-noise ratio) is about **the splat**: how much the image
  rendered by gsplat looks like the real one. Sections 5 and 5b compute it.

Both are in decibels and higher is better. For the PSNR, +3 dB means half the
mean squared error; for the SNR, +6 dB means half the noise.

---

## 1. Images (`images/`)

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| Images in the folder | Image files in `images/` | – | – |
| Resolutions | Different sizes present | only one | With `single_camera 1` COLMAP uses one camera for all of them: images from different lenses or sizes must be separated |
| Long side | Longest side, in pixels (median) | ≥ 1200 (⚠ < 1200, ✗ < 800) | Fewer pixels = fewer features, fewer points, less sharp splat. Extract frames at ~1600–1920 px |
| Portrait images | Fraction of images taller than wide | ≤ 50% | Film in landscape: wider horizontal field of view, more overlap |
| Images rotated only in EXIF | Images rotated only by the EXIF tag, not in the pixels | 0 | COLMAP and gsplat read the pixels: rotate them with PIL's `ImageOps.exif_transpose` |
| Sharpness | Variance of the Laplacian (how much fine detail there is), on the image downscaled to ≤ 1024 px | – | Depends on subject and resolution: compare it only within the same scene |
| Images with little detail | Sharpness < 50% of the scene median | ≤ 10% (✗ > 25%) | Blurry, out-of-focus images **or** smooth surfaces. Either way COLMAP finds no points there |
| Blurry images | Sharpness < 50% of the median of the 10 nearby images (±5) | ≤ 5% (✗ > 15%) | The nearby images have the same subject, so only motion blur counts here. Slower, more light. A long series of blurry images (> 5 in a row) does not show up here but under "little detail" |
| Mean brightness | Mean gray level 0–255 | – | Reference only |
| Brightness variation | Standard deviation / mean of the brightness over all images | – | Informative: it also changes when moving from a dark room to a bright one |
| Exposure jumps | Images whose brightness changes by > 15% compared with the previous one | ≤ 2% of the images (✗ > 5%) | Exposure not locked (AE lock). gsplat creates haze to explain brighter or darker images. The v2 photometry step corrects most of it |
| Saturated or black pixels | Images with more than 5% of pixels ≥ 250 or ≤ 5 | ≤ 5% of the images (✗ > 15%) | Windows and lamps against the light, dark areas: no reliable features or colors |
| Contrast | Standard deviation of the gray levels (median) | – | Low = flat images, few features |
| Noise σ | Noise estimated with Immerkær's method, at the original resolution | – | Phones and videos already reduce it: an estimate to compare runs |
| SNR | 20·log₁₀(brightness / σ), in dB (median and worst case) | ≥ 30 dB (✗ < 20) | Noisy images: more light, no night mode |
| Almost identical images | Mean difference from the previous image < 1.5 gray levels (on thumbnails) | ≤ 5% (✗ > 20%) | Camera standing still: useless frames that unbalance training. Remove them or lower fps |
| Large jumps between images | Difference from the previous > 3 × the median and > 20 gray levels | ⚠ if > 5% of the images | The camera moves too much between two frames: increase fps or move more slowly |

## 2. COLMAP: features and matching (`database.db`)

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| Images in the database | Images on which `feature_extractor` ran | = images in the folder | Images added later: redo COLMAP deleting `database.db` |
| Cameras in the database | Number and model of the cameras | 1 | Several cameras: `--ImageReader.single_camera 1` is missing or the images have different sizes |
| Focal length known from EXIF | Whether COLMAP read the focal length from the images | – | Without EXIF (video frames) COLMAP starts from 1.2 × long side and estimates it. The pairs come out `UNCALIBRATED`: normal |
| SIFT features per image | Feature points found per image (median, minimum, 10th percentile) | ≥ 1500 (✗ < 500) | Small, blurry or textureless images. It also lists the images below 300 |
| Image pairs compared | Pairs of images compared and matcher type | – | `exhaustive` compares them all; `sequential` only the ones close in time |
| Verified pairs | Pairs with a valid geometry and ≥ 15 reliable correspondences (inliers) | – | On a long path it is normal that they are few compared with those compared |
| Geometry type | How COLMAP explains each pair: `CALIBRATED` / `UNCALIBRATED` (real motion, good), `PLANAR` (plane with translation), `PANORAMIC` (rotation only), `PLANAR_OR_PANORAMIC` (cannot tell), `WATERMARK` (fixed text in the image, rejected) | – | See the row below |
| Pairs without parallax | Fraction of verified pairs that are `PANORAMIC` or `PLANAR_OR_PANORAMIC` | ≤ 25% (✗ > 50%) | The camera turned on the spot without moving, or only flat walls are in view. Without parallax there is no depth. Move 30–50 cm between images |
| Inliers per verified pair | Reliable correspondences per verified pair (median) | ≥ 100 (✗ < 40) | Little overlap or few features |
| Inliers / raw matches | Fraction of the matches found that survive the geometric check (median) | ≥ 50% (✗ < 30%) | Many wrong matches: tiles, grids, reflections, repetitive surfaces |
| Images connected to each image | With how many other images each image has a verified pair (median, minimum) | ≥ 10 (✗ < 4) | Little overlap: images with about 70% in common are needed |
| Isolated / weak images | Images with 0 or 1–2 verified pairs | – | They will almost certainly be discarded by the mapper |
| Groups of images not connected | Groups of images without pairs with the rest | 1 (✗ > 1) | COLMAP cannot join them: images connecting the areas are needed |

## 3. COLMAP: reconstruction (mapper)

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| Models produced by the mapper | How many models the mapper wrote (`sparse_raw/0`, `1`…) and how many images each has | 1 | If the extra models only contain images already in the main one, they are failed attempts: ignore them (·) |
| Images only in another model | Images that ended up in a model different from the one used by gsplat | 0 (✗ > 5% of the images) | The scene split: those images do not enter training. Connecting images are needed |
| gsplat uses the largest model | Whether `sparse/0` has at least as many images as the largest model | yes | Both pipelines pick the largest model by themselves; plain gsplat reads **only** `sparse/0` |
| Reconstruction attempts discarded | Reconstructions abandoned (from `log_mapper.txt`) and reason: `no initial pair`, `bad initial pair`, `insufficient size` | few | Many attempts = weak starting pairs. Often together with few features and little parallax |
| Failed attempts to add an image | `Could not register` lines in the log | – | The images see few already reconstructed points |
| Relaxed constraints | COLMAP lowered its requirements for the initial pair | – | Same signal: few really good pairs |

## 4. Final model (`sparse/0`, the one gsplat reads)

If `sparse/0` does not exist yet (diagnostics run right after the mapper), the
script uses the largest model in `sparse_raw/` and skips vertical and scale,
which are checked after the upright and scale steps.

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| Images registered / fraction used | Images in the model compared with those in the folder | ≥ 95% (✗ < 80%) | Discarded images do not enter training: the splat will be empty or wrong there |
| Groups of discarded images | For each run of discarded images: sharpness and features relative to the median, connected images, fraction of pairs without parallax | – | **This is the line that tells why.** Low sharpness or features → blurry or smooth images. Normal sharpness and features but few connected images → new area reached too quickly. Many pairs without parallax → turning on the spot |
| 3D points | Points of the sparse cloud | – | They become the initial Gaussians |
| Reprojection error | Mean distance in pixels between where a point is seen in the image and where the model puts it back | ≤ 1 px (✗ > 1.5) | Inaccurate poses or calibration: blurry images, rolling shutter, different lenses. It also lists the images with the highest error |
| Images that see each point (track) | From how many images each point is seen (mean) | ≥ 4 (✗ < 3) | Points seen by few images are unreliable |
| 3D points seen by each image | 3D points per image (median, minimum) | ≥ 300 (✗ < 100) | The pose of the image is weakly constrained |
| Triangulation angle | For each point, the maximum angle between the rays of the images that see it (median, on at most 30,000 points) and fraction below 2° | ≥ 4° (✗ < 2°) | Little parallax: uncertain depth and needle-like Gaussians. Move more, walk around the objects |
| Camera | Model, focal length (fx, fy), optical center (cx, cy), field of view, distortion (k1, k2, p1, p2) | – | A phone main lens has about 65–75° on the long side (less in videos, which are cropped) |
| \|fx/fy − 1\| | Difference between horizontal and vertical focal length | ≤ 3% (✗ > 8%) | Unstable calibration: try `--ImageReader.camera_model SIMPLE_RADIAL` |
| Optical center shifted | Distance of cx, cy from the image center | ≤ 5% | Cropped images or different lenses |
| Pixels kept by gsplat after undistortion | How much of the image is left after gsplat corrects the distortion and crops the borders (as gsplat does) | ≥ 85% (✗ < 70%) | Estimated distortion too large: try `SIMPLE_RADIAL` or `PINHOLE` |
| Camera path | Length of the camera path, median step and rotation between consecutive images | – | In meters only with `--aruco` (v2) or `--scale` (v1) |
| Longest / median step | The largest jump between two **consecutive** images (with no discarded ones in between) | ≤ 5× (✗ > 10×) | Two images close in time but far apart in the model: wrong pose. Check them in `colmap gui`, then remove them with `--exclude` |
| Steps rotating without moving | Steps with rotation > 5° and translation < 25% of the median step | ⚠ if > 10% of the steps | Turning on the spot gives no parallax |
| Extent of the points | X × Y × Z size of the cloud (2nd–98th percentile) | – | In meters with `--aruco`: compare with the real room |
| Very distant 3D points | Points beyond 5 times the typical distance from the center of the cameras | – | A few is normal (windows, wrong points) |
| Scale (`sim3.txt`) | Factor applied by `model_transformer` | ≠ 1 | Scale 1 = model **not in meters** (✗). Expected without `--aruco` (v2) or `--scale` (v1) |
| Vertical | Mean "down" axis of all images, compared with −Y (Y up) | ≤ 5° (✗ > 15°) | Tilted scene: redo `model_orientation_aligner` with the other `--method`. If it says "Y DOWN", the 180° rotation of the upright step is missing and viewers will show the scene upside down. It assumes the phone was held upright on average |

## 5. gsplat: training (`results*/`)

Without `--results` the script analyzes the most recent run and, if there are
others, lists them in a table to compare them.

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| Configuration | Strategy, steps, cap-max, data-factor, test-every, SH degree (from `cfg.yml`) | – | `normalize_world_space` enabled = ✗ (meters lost); `antialiased` = ⚠ (most viewers, e.g. the Unity plugin, do not use it) |
| Images for training / for evaluation | gsplat sorts the images by name and holds out one every `test-every` | – | With `--test-every 1000` almost all of them go to training |
| Initial Gaussians (COLMAP points) | COLMAP points the splat starts from | ≥ 20,000 (✗ < 5,000) | The splat starts poor: more features are needed (larger and sharper images) |
| PSNR | Mean similarity between real and rendered image, on the evaluation images (dB) | ≥ 25 (✗ < 20) | Check stages 1–4 first |
| SSIM | Structural similarity (edges, texture), from 0 to 1 | ≥ 0.85 (✗ < 0.75) | Details lost or distorted |
| LPIPS | Difference as perceived by a neural network, **lower is better** | ≤ 0.25 (✗ > 0.40) | Blurry images or with visible artifacts |
| Render time per image | Milliseconds per image in gsplat | – | Indicative: other viewers use another renderer |
| Final Gaussians / % of cap-max | How many Gaussians, compared with the limit | – | At 98% of the limit `--cap-max` can be raised, if memory allows it |
| Maximum GPU memory, training time | Memory peak and duration | – | To choose cap-max and steps |
| PSNR per evaluation image | Recomputed from the renders saved in `renders/` (real image on the left, render on the right) | – | The worst images show the weak areas. It can differ by ~0.1 dB from gsplat because the renders are 8-bit PNGs |
| Final loss | Mean training error in the last 10% of the steps (from TensorBoard) | – | To compare runs on the same scene |
| Loss drop | How much the loss goes down between 70–80% and 90–100% of the steps | – | If it still goes down more than 3%, more steps will improve the splat |
| Correlations | Spearman correlation (ρ, from −1 to 1) between the PSNR of each image and the other measures. Only with ≥ 15 images with PSNR, so usually with `--gpu` | – | ← marks \|ρ\| ≥ 0.4. For example, a positive ρ with sharpness = the blurry images are the worst rendered |

**Careful with the PSNR.** The evaluation images are interleaved with the training
ones, on the same path. The PSNR tells how good the splat is **close to the path**,
not at viewpoints far from where the camera went. A high PSNR does not guarantee
a good 360° view: look at `results/renders/turn360_final.jpg`.

### 5b. Render of all images (`--gpu`)

Loads the last checkpoint, prepares the images like gsplat (undistortion and crop)
and renders **every** image, training and evaluation. The checkpoint is saved one
step before gsplat's evaluation: the numbers can differ by ~0.1 dB from those of
section 5, but they are those of the exported splat.

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| Mean PSNR training / evaluation | PSNR on the images used for training and on those held out | – | – |
| Training − evaluation difference | How much better the splat is on the images seen in training | ≤ 3 dB (✗ > 6) | The splat memorizes the images: inaccurate poses, areas seen by few images, objects moved between images |
| Worst rendered images | The images with the lowest PSNR | – | Look at them: they are often at the edges of discarded or blurry areas |

### 5c. Training and evaluation error during training (`stats/curve.jsonl`)

Present when training was run with `tools/train.py`, which both pipelines use.
At every point of `--eval-steps` (15 with the pipelines) it measures PSNR, SSIM and
LPIPS on two groups of images:

- **evaluation images**: one every 8, never used for training;
- **training images**: a fixed sample of the same size, spread over the whole video.

It is the "training error / validation error" pair of machine learning. The PSNR
is an error the other way round: the higher, the more the render looks like the image.

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| Step-by-step table | Training and evaluation PSNR, difference, evaluation SSIM and LPIPS, Gaussians | – | – |
| Best evaluation PSNR | The step at which the splat was best on the never-seen images | at the last step | If after that step the evaluation drops by more than 0.3 dB while training rises: **overfitting**. Train again with that many steps, or fewer Gaussians or more images |
| Training − evaluation difference (end) | As in 5b, but on the training sample | ≤ 3 dB (✗ > 6) | As in 5b |
| Growth of the difference in the second half | How much the difference grows between the middle and the end of training | – | Over 1 dB with a flat evaluation (less than +0.3 dB): start of overfitting |
| Evaluation PSNR in the last 20% of the steps | How much the evaluation still improves towards the end | – | Over +0.3 dB: more steps help. About 0: more steps help little |

The evaluation images are on the same path as the training ones (one every 8):
the curve tells how well the splat generalizes **between nearby images**, not far from the path.

## 6. Splat (`.ply`)

Analyzes the last `.ply` in `ply/`. "Visible" = Gaussians with opacity > 0.1,
the ones that really show.

| Parameter | What it measures | Good | If out of range |
|---|---|---|---|
| File | Size and degree of the spherical harmonics (SH, colors that change with the view) | – | About 240 MB per million Gaussians with SH 3 |
| Gaussians with NaN/infinity | Invalid values | 0 | Unstable training: train again |
| Opacity median / almost transparent | Fraction of Gaussians with opacity < 0.05 | with `default`: ≤ 30% (✗ > 50%) | Normal with `mcmc` (opacity regularization pushes them down): they weigh on the render, they can be removed in SuperSplat or with `tools/v2/cleanup.py` |
| Needle-like | Visible with the longest axis > 10 × the middle one | ≤ 15% (✗ > 30%) | Seen from few angles: streaks when moving off the path |
| Extent of the splat | X × Y × Z of the visible ones (1st–99th percentile) | – | In meters if the scale was applied |
| Giants | Visible with radius (σ) > 5% of the diagonal of the COLMAP cloud | ≤ 1% (✗ > 5%) | Large blurry blobs where images are few or far away |
| Far from the COLMAP points | Visible outside the extent of the COLMAP points grown by 50% | ≤ 5% (✗ > 15%) | Background outside the windows or floaters: clean up in SuperSplat |
| Stuck to the cameras | Visible closer to a camera than 10% of the typical scene depth | ≤ 2% (✗ > 5%) | Floaters in front of the lens: they compensate for inconsistent images (exposure, poses, moving objects). Clean up and fix the cause |

If training was done without `--no-normalize-world-space`, the `.ply` is in
coordinates different from COLMAP and the comparisons with the cameras are skipped.

## 7. Times

Duration of each stage, taken from the `Elapsed time` lines of the `log_*.txt`
files. The training time is in section 5. Both pipelines save the logs by themselves.

---

## Files produced (`SCENE/diagnostics/`)

| File | Content |
|---|---|
| `report.txt` | The text printed on screen |
| `report.json` | All the numbers per section and the list of problems: to compare two runs |
| `per_image.csv` | One row per image (columns below) |
| `per_image.png` | The main measures image by image. The red bands are the images discarded by COLMAP: you see right away what happens before and after a hole |
| `training.png` | Training curves (see below). Loss, Gaussians, memory and speed need TensorBoard (`gpu` environment); PSNR, SSIM, LPIPS and difference need `stats/curve.jsonl` (5c) |
| `splat.png` | Histograms of the final Gaussians: opacity, size of the longest axis, shape (long axis / middle axis), with the thresholds of section 6 |

### How to read `training.png`

| Panel | What it shows | What to look for |
|---|---|---|
| Training loss | The function gsplat minimizes: 0.8 × L1 + 0.2 × (1 − SSIM), plus regularizations. It is measured at every step on a single image, that is why it is noisy (light line) and you look at the moving average | It must go down and flatten. If it still goes down at the end, more steps help |
| PSNR | Training (blue) and evaluation (orange) error. The dashed line is the step with the best evaluation | The two curves must rise together. Orange going down while blue goes up = overfitting |
| Training − evaluation difference | Blue minus orange of the PSNR panel | Low and flat is good. Growing = the splat memorizes |
| Gaussians | Number of Gaussians; with `mcmc` they grow by 5% every 100 steps up to `cap-max` | If it hits `cap-max` early, the limit holds the quality back (raise it if memory allows) |
| SSIM, LPIPS | Like the PSNR, but on structure (SSIM) and perceived similarity (LPIPS, lower is better) | Same rules as the PSNR |
| GPU memory | Maximum memory used | With 8 GB, careful above 6–7 GB |
| Speed | Steps per second, without the evaluation pauses | It goes down as the Gaussians grow: useful to estimate how long a longer training will take |

### Columns of `per_image.csv`

| Column | Meaning |
|---|---|
| `name` | File name |
| `registered` | 1 if the image is in the model used by gsplat |
| `raw_model` | Which mapper model it ended up in (`0`, `1`, `0+1`…) |
| `split` | `train` or `val` for gsplat |
| `width`, `height` | Pixels |
| `sharpness`, `sharpness_rel_neighbors` | Variance of the Laplacian; ratio with the median of the 10 nearby images |
| `low_detail`, `blurry` | 1 if below 50% of the median of the scene / of the nearby images |
| `brightness`, `saturated_pct`, `black_pct`, `contrast` | Exposure |
| `noise_sigma`, `snr_db` | Estimated noise and SNR |
| `diff_from_prev` | Mean difference from the previous image (0–255) |
| `keypoints` | SIFT features |
| `neighbors`, `inliers_total` | Connected images and total of the reliable correspondences |
| `no_parallax_pairs_pct` | % of the image's pairs explained by a pure rotation or by a plane |
| `observations_3d` | 3D points seen |
| `reprojection_error_px` | Mean error of the image |
| `median_depth` | Median distance of the points seen (model units) |
| `step_from_prev`, `rotation_from_prev_deg` | Translation and rotation compared with the previous registered image |
| `psnr_val` | PSNR from gsplat's evaluation renders |
| `psnr_render`, `ssim_render` | PSNR and SSIM of each image (only with `--gpu`) |

## The thresholds

The thresholds are **rules of thumb**, chosen from what usually works with COLMAP
and 3DGS, not official values. They are all in the `THRESHOLDS` dictionary at the
top of the script, in the form (warning, severe, direction). The most reliable way
to use them is to **compare two runs of the same scene** (`report.json`): if a
parameter improves and the splat improves, that parameter matters for your scene.
