"""gsplat training with learning curves (training and evaluation error).

This is gsplat's simple_trainer.py with the same arguments. Only the evaluation changes:
at every step in --eval-steps it measures PSNR, SSIM and LPIPS both on the evaluation
images and on a fixed sample of training images, and appends them to
RESULT_DIR/stats/curve.jsonl (one line per step). tools/diagnostics.py plots them.

The comparison images (renders/) and val_stepN.json are saved only at the last step,
as before: saving them at every evaluation would cost ~50 MB each time.

    python tools/train.py mcmc --data-dir data/room --result-dir data/room/results \\
        --max-steps 7000 --eval-steps 500 1000 1500 ... 7000 --no-normalize-world-space ...

The v1 pipeline (tools/pipeline.py) uses it instead of simple_trainer.py; tools/v2/train_v2.py
builds on it.
"""
import json
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import torch
import tqdm

EXAMPLES = Path(__file__).resolve().parent.parent / "third_party" / "gsplat" / "examples"
sys.path.insert(0, str(EXAMPLES))
import simple_trainer as st  # noqa: E402

MAX_TRAIN_IMAGES = 40  # training images measured at every evaluation (fixed sample)

_train_orig = st.Runner.train
_eval_orig = st.Runner.eval


@torch.no_grad()
def measure(runner, dataset, indices):
    """Mean PSNR, SSIM, LPIPS of the render on images `indices` of `dataset`, like Runner.eval."""
    cfg, dev = runner.cfg, runner.device
    m = {"psnr": [], "ssim": [], "lpips": []}
    for i in indices:
        d = dataset[int(i)]
        gt = (d["image"][None].to(dev) / 255.0)
        H, W = gt.shape[1:3]
        col, _, _ = runner.rasterize_splats(
            camtoworlds=d["camtoworld"][None].to(dev), Ks=d["K"][None].to(dev), width=W, height=H,
            sh_degree=cfg.sh_degree, near_plane=cfg.near_plane, far_plane=cfg.far_plane,
            masks=d["mask"][None].to(dev) if "mask" in d else None)
        p, g = col.clamp(0, 1).permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
        m["psnr"].append(runner.psnr(p, g).item())
        m["ssim"].append(runner.ssim(p, g).item())
        m["lpips"].append(runner.lpips(p, g).item())
    return {"psnr": float(np.mean(m["psnr"])), "psnr_min": float(np.min(m["psnr"])),
            "ssim": float(np.mean(m["ssim"])), "lpips": float(np.mean(m["lpips"])), "images": len(indices)}


def train(self):
    self._t0, self._t_eval = time.time(), 0.0
    n = len(self.trainset)
    k = min(n, max(10, min(len(self.valset), MAX_TRAIN_IMAGES)))
    self._train_sample = np.unique(np.linspace(0, n - 1, k).round().astype(int))
    (Path(self.stats_dir) / "curve.jsonl").write_text("")
    return _train_orig(self)


@torch.no_grad()
def eval_with_curve(self, step, stage="val"):
    t = time.time()
    if step >= self.cfg.max_steps - 1:  # last step: also the original evaluation (images, json)
        _eval_orig(self, step, stage)
    val = measure(self, self.valset, range(len(self.valset)))
    tr = measure(self, self.trainset, self._train_sample)
    row = {"step": step + 1,
           "train_time_s": round(time.time() - self._t0 - self._t_eval - (time.time() - t), 2),
           "num_GS": len(self.splats["means"]),
           "mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3),
           "train": tr, "val": val}
    with open(Path(self.stats_dir) / "curve.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    for split, mm in (("train", tr), ("val", val)):
        for k in ("psnr", "ssim", "lpips"):
            self.writer.add_scalar(f"curve/{split}_{k}", mm[k], step)
    self.writer.flush()
    tqdm.tqdm.write(f"step {step + 1}: PSNR training {tr['psnr']:.2f} · evaluation {val['psnr']:.2f} · "
                    f"difference {tr['psnr'] - val['psnr']:+.2f} dB · Gaussians {row['num_GS']:,}",
                    file=sys.stderr)
    self._t_eval += time.time() - t


st.Runner.train = train
st.Runner.eval = eval_with_curve

if __name__ == "__main__":
    # The __main__ block of simple_trainer.py (mcmc/default configs, tyro, optional imports),
    # executed inside its own module, so it stays identical to gsplat's.
    source = Path(st.__file__).read_text()
    block = textwrap.dedent(source.split('if __name__ == "__main__":', 1)[1])
    exec(compile(block, st.__file__, "exec"), st.__dict__)
