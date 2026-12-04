"""Launch Difix3D's gsplat trainer with two documented adjustments (remote, sandbox venv).

What:  runs Difix3D/examples/gsplat/simple_trainer_difix3d.py unchanged (via runpy, as if it
       were started from the command line) after two small patches made from outside:
       1. Train/validation split = the one our teammate trained with (gsplat standard): every 8th
          frame is held out for validation, the other 7/8 train. Difix3D's own dataset code does
          the opposite (trains on every 8th frame: it was written for a sparse-view benchmark).
       2. Target viewpoints for the "novel" views: Difix3D moves training cameras step by step
          (0.5 per fix round) toward the validation cameras, renders there, fixes the renders
          with Difix and trains on them. Our validation frames sit between training frames on
          the walked path, so that would only improve views we already have photos for. Instead
          the targets are cameras OFF the capture path: every 2nd training camera moved 0.8 m
          (horizontally) toward the middle of the room and 0.3 m up or down (height kept between
          1.2 m and 2.2 m), same orientation. Targets closer than 0.10 m to a COLMAP point (inside
          or touching an object; the real cameras are 0.05-0.51 m, median 0.23 m, from the nearest
          sparse point, so a larger threshold drops almost everything) are dropped. They are
          saved to <result_dir>/novel_targets.npy.
       4. NO_DIFIX=1 skips loading the Difix model (runs without fix steps), see section 4.
       3. Reference photos are centre-cropped to the size of the undistorted renders (a few
          pixels) before the repo's Difix call; see section 3 below.
Why:   the Unity viewer is navigated freely, so the useful gain is in views away from the path.
       The Difix model, the pipeline call and the training loop stay exactly as in the repo.
How it connects: started by train_difix3d.sh, which passes the trainer's own CLI arguments
       through (e.g. default --data_dir ... --ckpt ...). Scene coordinates are metric (meters,
       Y up), the world space is not normalized, so offsets in meters are meaningful.
"""

import os
import runpy
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SANDBOX = Path(os.environ["SANDBOX"])
REPO = SANDBOX / "Difix3D"
TRAINER = REPO / "examples" / "gsplat" / "simple_trainer_difix3d.py"
sys.path[:0] = [str(REPO / "examples" / "gsplat"), str(REPO), str(SANDBOX / "shims")]

from datasets import colmap as C
from examples import utils as U

TEST_EVERY = 8
TOWARD_CENTRE_M, UP_DOWN_M, MIN_Y, MAX_Y, MIN_CLEARANCE_M = 0.8, 0.3, 1.2, 2.2, 0.10


def arg(name, default=None):
    """Value after `--name` in the trainer's CLI arguments."""
    argv = sys.argv[1:]
    return argv[argv.index(name) + 1] if name in argv else default


# --- 1. split: train = frames with index % 8 != 0, validation = index % 8 == 0 -------------
_orig_init = C.Dataset.__init__


def _dataset_init(self, parser, split="train", *args, **kwargs):
    _orig_init(self, parser, split, *args, **kwargs)
    if parser.test_every > 1:   # 0 (novel-view datasets) and 1 keep the repo's behaviour
        idx = np.arange(len(parser.image_names))
        keep = (idx % parser.test_every != 0) if split == "train" else (idx % parser.test_every == 0)
        self.indices = idx[keep]


C.Dataset.__init__ = _dataset_init


# --- 2. off-path target viewpoints ---------------------------------------------------------
def make_targets(data_dir, factor):
    parser = C.Parser(data_dir=data_dir, factor=factor, normalize=False, test_every=TEST_EVERY)
    c2w, pts = parser.camtoworlds, parser.points
    centre = np.median(pts[:, [0, 2]], axis=0)          # middle of the room on the floor plane
    tree = cKDTree(pts)
    train_idx = [i for i in range(len(c2w)) if i % TEST_EVERY != 0][::2]
    targets, sources, dropped = [], [], 0
    for k, i in enumerate(train_idx):
        pose = c2w[i].copy()
        pos = pose[:3, 3].copy()
        d = centre - pos[[0, 2]]
        dist = float(np.linalg.norm(d))
        if dist > 1e-3:
            step = min(TOWARD_CENTRE_M, dist) * d / dist
            pos[0] += step[0]
            pos[2] += step[1]
        pos[1] = np.clip(pos[1] + (UP_DOWN_M if k % 2 == 0 else -UP_DOWN_M), MIN_Y, MAX_Y)
        if tree.query(pos)[0] < MIN_CLEARANCE_M:
            dropped += 1
            continue
        sources.append(pose[:3, 3].copy())
        pose[:3, 3] = pos
        targets.append(pose)
    targets = np.stack(targets)
    moved = np.linalg.norm(targets[:, :3, 3] - np.stack(sources), axis=1)   # metres moved
    print(f"[launcher] {len(parser.image_names)} frames: train {sum(1 for i in range(len(c2w)) if i % TEST_EVERY)}, "
          f"validation {sum(1 for i in range(len(c2w)) if i % TEST_EVERY == 0)}")
    print(f"[launcher] {len(targets)} off-path target views ({dropped} dropped: < {MIN_CLEARANCE_M} m "
          f"from a COLMAP point); room centre (x, z) = {centre.round(2).tolist()}; "
          f"heights {targets[:, 1, 3].min():.2f}-{targets[:, 1, 3].max():.2f} m; "
          f"typical offset ~{np.median(moved):.2f} m")
    return targets


data_dir, factor, result_dir = arg("--data_dir"), int(arg("--data_factor", 4)), arg("--result_dir")
TARGETS = make_targets(data_dir, factor)
Path(result_dir).mkdir(parents=True, exist_ok=True)
np.save(Path(result_dir) / "novel_targets.npy", TARGETS)

_orig_shift = U.CameraPoseInterpolator.shift_poses


def _shift_toward_targets(self, training_poses, testing_poses, distance=0.1, threshold=0.1):
    """Same stepping as the repo, but toward the off-path targets instead of validation poses."""
    return _orig_shift(self, training_poses, TARGETS, distance=distance, threshold=threshold)


U.CameraPoseInterpolator.shift_poses = _shift_toward_targets

# --- 3. reference photo size = render size --------------------------------------------------
# The camera is OPENCV with tiny distortion (k1 0.0017, k2 -0.0094), so the trainer undistorts and
# its renders are cropped by a few pixels (952 instead of 960 wide at data_factor 2), while the
# reference photos stay 960 wide; the pipeline concatenates both and fails on the size mismatch.
# The undistortion crop is centred, so the reference is centre-cropped to the render's size
# (resized only if it were smaller). Only the reference changes; the Difix call is the repo's.
from src import pipeline_difix as P

_orig_call = P.DifixPipeline.__call__


def _call_with_matching_ref(self, *args, **kwargs):
    image, ref = kwargs.get("image"), kwargs.get("ref_image")
    if image is not None and ref is not None and ref.size != image.size:
        (w, h), (rw, rh) = image.size, ref.size
        if rw >= w and rh >= h:
            left, top = (rw - w) // 2, (rh - h) // 2
            kwargs["ref_image"] = ref.crop((left, top, left + w, top + h))
        else:
            kwargs["ref_image"] = ref.resize((w, h))
    return _orig_call(self, *args, **kwargs)


P.DifixPipeline.__call__ = _call_with_matching_ref

# --- 4. optional: do not load Difix at all (runs without Difix rounds) -----------------------
# The trainer always loads nvidia/difix_ref onto the GPU in its constructor (about 9-13 GB), even
# when no fix step falls inside the run. With NO_DIFIX=1 a placeholder is loaded instead, which
# frees that memory for full-resolution training. Calling it raises, so a run that does reach a
# fix step fails loudly instead of silently skipping Difix.
if os.environ.get("NO_DIFIX") == "1":
    class _NoDifix:
        def set_progress_bar_config(self, **kwargs):
            pass

        def to(self, *args, **kwargs):
            return self

        def __call__(self, *args, **kwargs):
            raise RuntimeError("NO_DIFIX=1 but the trainer reached a Difix fix step")

    P.DifixPipeline.from_pretrained = classmethod(lambda cls, *a, **k: _NoDifix())
    print("[launcher] NO_DIFIX=1: Difix model not loaded")

# --- run the unchanged trainer as __main__ ------------------------------------------------
sys.argv = [str(TRAINER)] + sys.argv[1:]
runpy.run_path(str(TRAINER), run_name="__main__")
