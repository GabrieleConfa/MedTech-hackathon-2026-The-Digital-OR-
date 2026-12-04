"""PSNR, SSIM and LPIPS of renders and Difix outputs against the real photos (remote, sandbox venv).

What:  for every view in inputs/views.json whose photo has the SAME pose as the render
       (held-out training cameras), computes
         PSNR  - peak signal-to-noise ratio (dB, higher = closer to the photo, pixel-exact),
         SSIM  - structural similarity (0..1, higher = closer local structure),
         LPIPS - learned perceptual image patch similarity (AlexNet, lower = looks closer),
       for: render vs photo, Difix vs photo, Difix-ref vs photo. Views whose photo is only the
       NEAREST one (novel / off-path poses) get no metrics: a different pose would dominate them.
Why:   numbers that say whether Difix brings the image closer to reality or only makes it
       look sharper (diffusion models can do the second without the first).
How it connects: run by metrics.sh after the Difix runs; reads inputs/ and outputs/run_*;
       writes outputs/metrics.json. lpips/torchmetrics come from Difix's requirements.txt; the
       AlexNet backbone weights download into $TORCH_HOME (inside the sandbox).
"""

import json
import os
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)

SANDBOX = Path(os.environ["SANDBOX"])
RUNS = {"render": None, "difix": "outputs/run_difix", "difix_ref": "outputs/run_difix_ref"}


def load(path, size):
    """Image as a 1x3xHxW float tensor in [0, 1], resized (bicubic) to `size` if needed.

    Difix may return a slightly different size than its input; resizing to the photo's size
    is recorded in the output so the reader knows.
    """
    img = Image.open(path).convert("RGB")
    resized = img.size != size
    if resized:
        img = img.resize(size, Image.BICUBIC)
    t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return t.cuda(), resized


def main():
    meta = json.loads((SANDBOX / "inputs" / "views.json").read_text())
    net = lpips.LPIPS(net="alex").cuda().eval()
    rows = []
    for view in meta["views"]:
        if not view["same_pose"]:
            continue
        photo_img = Image.open(SANDBOX / "inputs" / view["photo_file"])
        photo, _ = load(SANDBOX / "inputs" / view["photo_file"], photo_img.size)
        row = {"view": view["id"]}
        for name, folder in RUNS.items():
            path = (SANDBOX / "inputs" / view["render"]) if folder is None \
                else SANDBOX / folder / f"{view['id']}.png"
            if not path.exists():
                continue
            img, resized = load(path, photo_img.size)
            with torch.no_grad():
                row[name] = {
                    "psnr": round(float(peak_signal_noise_ratio(img, photo, data_range=1.0)), 3),
                    "ssim": round(float(structural_similarity_index_measure(img, photo, data_range=1.0)), 4),
                    # LPIPS expects inputs in [-1, 1].
                    "lpips": round(float(net(img * 2 - 1, photo * 2 - 1)), 4),
                    "resized_to_photo": resized,
                }
        rows.append(row)
        print(json.dumps(row))
    (SANDBOX / "outputs" / "metrics.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
