"""v2 training: tools/train.py (training and evaluation curves) + the v2 changes.

Same arguments as gsplat's simple_trainer.py, plus these (details in docs/V2_CHANGES.md):

  --weights-dir weights    per-pixel loss weights (PNG from tools/v2/photometry.py); "" = off
  --depth-dir depth        dense depth maps (tools/v2/depth_maps.py) added to the COLMAP points
                           in the depth loss (needs --depth-loss); "" = COLMAP points only
  --depth-samples 20000    pixels with depth used per image at every step
  --sigma-max 0.03         maximum radius of a Gaussian, as a fraction of the scene diagonal
                           (0 = no limit)
  --aniso-max 10           long axis at most 10 times the middle axis: no needles (0 = no limit)
  --cleanup-at 0.85        at this fraction of the steps: cleanup (tools/v2/cleanup.py), then
                           training goes on normally and mcmc fills the holes (0 = no cleanup)
  --min-opacity --min-contribution --empty-margin --empty-fraction --bbox-margin --protect
                           cleanup thresholds
  --turn-360 / --no-turn-360   360° render from the center of the camera path, in renders/
  --gpu-load 1.0           fraction of time the GPU works (0.6 = pause after every step:
                           lower average power and less heat, training ~1.7 times longer)

How they enter gsplat's training, without changing its code:
  - weights: the Dataset puts them in data["mask"] as numbers (gsplat uses "mask" only as
    boolean); rasterize_splats intercepts them and the loss sees render' = image + w·(render − image),
    i.e. a per-pixel weighted L1 (and approximately SSIM).
  - depth: the Dataset adds pixels with depth to data["points"]/data["depths"], which gsplat's
    depth loss already uses for the COLMAP points.
  - scale limits and cleanup: after every step_post_backward of the strategy.
"""
import json
import math
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tools/: train.py (v1)
import train as v1  # noqa: E402  imports simple_trainer (v1.st) and adds the curves
import cleanup  # noqa: E402

st = v1.st
from gsplat.strategy import DefaultStrategy, MCMCStrategy  # noqa: E402
from gsplat.strategy.ops import remove  # noqa: E402


@dataclass
class ConfigV2(st.Config):
    weights_dir: str = "weights"
    depth_dir: str = "depth"
    depth_samples: int = 20_000
    sigma_max: float = 0.03
    aniso_max: float = 10.0
    cleanup_at: float = 0.85
    min_opacity: float = 0.005
    min_contribution: float = 0.0
    empty_margin: float = 0.15
    empty_fraction: float = 0.6
    bbox_margin: float = 0.05
    protect: float = 0.01
    turn_360: bool = True
    gpu_load: float = 1.0  # fraction of time the GPU works: 0.6 = pause after every step, ~1.7× slower


st.Config = ConfigV2  # the __main__ block of simple_trainer builds its configs with this class

_CTX = {}          # folders and samples, read by the Dataset (also in the DataLoader processes)
_WEIGHT = [None]   # per-pixel weights of the image of the current step
_RUNNER = [None]


# ---------------------------------------------------------------------------
# Dataset: per-pixel weights and dense depth
# ---------------------------------------------------------------------------
_getitem_orig = st.Dataset.__getitem__


def getitem(self, item):
    data = _getitem_orig(self, item)
    if self.split != "train" or not _CTX:
        return data
    P = self.parser
    index = self.indices[item]
    name, cid = P.image_names[index], P.camera_ids[index]
    H, W = data["image"].shape[:2]
    weight = None
    if _CTX.get("weights") is not None and "mask" not in data:
        f = _CTX["weights"] / (Path(name).stem + ".png")
        if f.is_file():
            p = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if cid in P.mapx_dict:  # same undistortion as the image
                p = cv2.remap(p, P.mapx_dict[cid], P.mapy_dict[cid], cv2.INTER_NEAREST)
                x, y, w, h = P.roi_undist_dict[cid]
                p = p[y:y + h, x:x + w]
            if p.shape == (H, W):
                weight = p.astype(np.float32) / 255.0
                data["mask"] = torch.from_numpy(weight)
    if self.load_depths and _CTX.get("depth") is not None:
        D = cleanup.load_depth(_CTX["depth"], name)
        if D is not None:
            n = _CTX["samples"]
            # torch.rand and not np.random: torch has a different seed in every DataLoader process
            u = (torch.rand(n) * (W - 1)).numpy()
            v = (torch.rand(n) * (H - 1)).numpy()
            xr, yr = cleanup.original_pixels(P, cid, u, v)
            Wr, Hr = cleanup.original_size(P, cid)
            d = D[np.clip((yr * D.shape[0] / Hr).astype(int), 0, D.shape[0] - 1),
                  np.clip((xr * D.shape[1] / Wr).astype(int), 0, D.shape[1] - 1)]
            ok = d > 0
            if weight is not None:  # no depth on saturated pixels
                ok &= weight[np.round(v).astype(int), np.round(u).astype(int)] >= 0.999
            data["points"] = torch.cat([data["points"], torch.from_numpy(np.stack([u[ok], v[ok]], 1)).float()])
            data["depths"] = torch.cat([data["depths"], torch.from_numpy(d[ok]).float()])
    return data


st.Dataset.__getitem__ = getitem


# ---------------------------------------------------------------------------
# Per-pixel weighted loss
# ---------------------------------------------------------------------------
_rast_orig = st.Runner.rasterize_splats


def rasterize_splats(self, camtoworlds, Ks, width, height, masks=None, **kw):
    if masks is not None and masks.is_floating_point():
        _WEIGHT[0], masks = masks, None
    else:
        _WEIGHT[0] = None
    return _rast_orig(self, camtoworlds, Ks, width, height, masks=masks, **kw)


def _blend(a, b):
    """render' = image + w·(render − image): L1(render', image) = weighted L1."""
    p = _WEIGHT[0]
    if p is None or a.shape != b.shape or a.dim() != 4:
        return a
    if a.shape[:3] == p.shape:                                   # [1, H, W, 3]
        return b + p[..., None] * (a - b)
    if a.shape[0] == p.shape[0] and a.shape[2:] == p.shape[1:]:  # [1, 3, H, W]
        return b + p[:, None] * (a - b)
    return a


class _WeightedF:
    """torch.nn.functional for simple_trainer, with a weighted l1_loss."""

    def __getattr__(self, k):
        return getattr(torch.nn.functional, k)

    @staticmethod
    def l1_loss(a, b, *args, **kw):
        return torch.nn.functional.l1_loss(_blend(a, b), b, *args, **kw)

    @staticmethod
    def grid_sample(*args, **kw):
        # Only used by simple_trainer's depth loss, which computes where(d > 0, 1/d, 0). Where no
        # Gaussian covers the pixel, d is exactly 0 and the gradient of 1/d becomes 0·∞ = NaN (rare
        # with COLMAP points only, immediate with dense pixels). d = +∞ gives the same 1/d = 0, without NaN.
        d = torch.nn.functional.grid_sample(*args, **kw)
        return torch.where(d > 0, d, torch.full_like(d, float("inf")))


_ssim_orig = st.fused_ssim
st.F = _WeightedF()
st.fused_ssim = lambda a, b, *args, **kw: _ssim_orig(_blend(a, b), b, *args, **kw)
st.Runner.rasterize_splats = rasterize_splats


# ---------------------------------------------------------------------------
# After every step: scale limits, cleanup, 360° turn
# ---------------------------------------------------------------------------
def turn(r, name):
    views = cleanup.views_from_parser(r.parser, r.trainset.indices)
    dev = r.device

    @torch.no_grad()
    def render(c2w, K, W, H):
        col, _, _ = r.rasterize_splats(
            camtoworlds=torch.as_tensor(c2w, dtype=torch.float32, device=dev)[None],
            Ks=torch.as_tensor(K, dtype=torch.float32, device=dev)[None], width=W, height=H,
            sh_degree=r.cfg.sh_degree, near_plane=r.cfg.near_plane, far_plane=r.cfg.far_plane)
        return (col[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    cleanup.turn_360(render, views, Path(r.render_dir) / name)


def clean(r, step):
    cfg = r.cfg
    t = time.time()
    if cfg.turn_360:
        turn(r, "turn360_before_cleanup.jpg")
    sp = r.splats
    s = cleanup.Thresholds(cfg.min_opacity, cfg.min_contribution, cfg.empty_margin, cfg.empty_fraction,
                           cfg.bbox_margin, cfg.protect)
    to_remove, counts, info = cleanup.criteria(
        sp["means"].detach(), sp["quats"].detach(), torch.exp(sp["scales"].detach()),
        torch.sigmoid(sp["opacities"].detach()), cleanup.views_from_parser(r.parser, r.trainset.indices),
        r.parser, _CTX.get("depth"), r.parser.points, s, r.device)
    remove(params=r.splats, optimizers=r.optimizers, state={}, mask=to_remove)  # state={}: leave mcmc's binoms alone
    torch.cuda.empty_cache()
    row = {"step": step + 1, **counts, "info": info, "seconds": round(time.time() - t, 1)}
    (Path(r.stats_dir) / "cleanup.json").write_text(json.dumps(row, indent=1))
    print(f"Cleanup at step {step + 1}: " + cleanup.summary(counts), flush=True)
    for k, v in info.items():
        print(f"  {k}: {v}", flush=True)


def after_step(r, step):
    cfg = r.cfg
    if cfg.gpu_load < 1:  # pause proportional to the step duration (at most 1 s, e.g. after an evaluation)
        now = time.time()
        time.sleep(min(1.0, max(0.0, now - r._t_step) * (1 / max(cfg.gpu_load, 0.05) - 1)))
    r._t_step = time.time()
    # depth loss: off for the first w steps, then it ramps up to the full value over another w steps
    w = r._depth_ramp
    if w > 0:
        cfg.depth_lambda = r._depth_lambda * min(max((step + 1 - w) / w, 0.0), 1.0)
    if step % 100 == 0 and not torch.isfinite(r.splats["means"]).all():
        raise RuntimeError(f"NaN values in the Gaussians at step {step + 1}: try a lower --depth-lambda "
                           "or turn off --bilateral-grid, to find out which change causes them")
    with torch.no_grad():
        s = r.splats["scales"]  # log of the three standard deviations
        if cfg.sigma_max > 0:
            s.clamp_(max=math.log(cfg.sigma_max * r._diag))
        if cfg.aniso_max > 0:
            middle = s.median(dim=1).values
            s.copy_(torch.minimum(s, middle[:, None] + math.log(cfg.aniso_max)))
    if step == r._cleanup_step:
        clean(r, step)
    if step == cfg.max_steps - 1 and cfg.turn_360:
        turn(r, "turn360_final.jpg")


def _wrap(cls):
    orig = cls.step_post_backward

    def step_post_backward(self, params, optimizers, state, step, info, *args, **kw):
        out = orig(self, params, optimizers, state, step, info, *args, **kw)
        r = _RUNNER[0]
        if r is not None and params is r.splats:
            after_step(r, step)
        return out
    cls.step_post_backward = step_post_backward


_wrap(MCMCStrategy)
_wrap(DefaultStrategy)


# ---------------------------------------------------------------------------
# train: prepares the context and calls train of train.py (curves) -> simple_trainer
# ---------------------------------------------------------------------------
_train_v1 = st.Runner.train


def train(self):
    cfg = self.cfg
    dd = Path(cfg.data_dir)
    weights = dd / cfg.weights_dir if cfg.weights_dir else None
    depth = dd / cfg.depth_dir if cfg.depth_dir else None
    _CTX.update(weights=weights if weights and weights.is_dir() else None,
                depth=depth if depth and depth.is_dir() and any(depth.glob("*.npy")) else None,
                samples=cfg.depth_samples)
    self._diag = cleanup.diagonal(self.parser.points)
    self._cleanup_step = int(cfg.cleanup_at * cfg.max_steps) if 0 < cfg.cleanup_at < 1 else -1
    self._depth_lambda = cfg.depth_lambda
    # (the first step already uses the full value: cfg.yml is written afterwards, with the intended value)
    self._depth_ramp = min(500, cfg.max_steps // 20) if cfg.depth_loss else 0
    self._t_step = time.time()
    _RUNNER[0] = self
    n_weights = len(list(_CTX["weights"].glob("*.png"))) if _CTX["weights"] else 0
    n_depth = len(list(_CTX["depth"].glob("*.npy"))) if _CTX["depth"] else 0
    yes_no = lambda x: "yes" if x else "no"
    print(f"[v2] per-pixel weights: {n_weights} images · dense depth: {n_depth} images · "
          f"depth loss {'yes (λ=' + format(cfg.depth_lambda, 'g') + ')' if cfg.depth_loss else 'no'} · "
          f"bilateral grid {yes_no(cfg.use_bilateral_grid)} · random background {yes_no(cfg.random_bkgd)}")
    print(f"[v2] scene diagonal {self._diag:.3f} · max σ {cfg.sigma_max * self._diag:.3f} · max aniso {cfg.aniso_max:g} · "
          f"cleanup at step {self._cleanup_step + 1 if self._cleanup_step > 0 else 'never'}", flush=True)
    return _train_v1(self)


st.Runner.train = train

if __name__ == "__main__":
    # The __main__ block of simple_trainer.py, executed inside its own module (like tools/train.py):
    # the "default" and "mcmc" configs are built with ConfigV2, so they accept the new arguments.
    source = Path(st.__file__).read_text()
    block = textwrap.dedent(source.split('if __name__ == "__main__":', 1)[1])
    exec(compile(block, st.__file__, "exec"), st.__dict__)
