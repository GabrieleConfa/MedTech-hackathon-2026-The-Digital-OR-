"""Pure-PyTorch stand-in for the `fused_ssim` package (remote, Step 3 only).

What:  provides `fused_ssim(img1, img2, padding="same" | "valid")` with the same meaning as the
       CUDA package https://github.com/rahul-goel/fused-ssim: SSIM with an 11x11 Gaussian window
       (sigma 1.5), constants C1 = 0.01^2 and C2 = 0.03^2 for images in [0, 1], computed per
       colour channel and averaged over all pixels; "valid" drops the border where the window
       does not fit. It is differentiable through ordinary autograd.
Why:   Difix3D's gsplat trainer imports `from fused_ssim import fused_ssim` for its SSIM loss.
       The real package must be compiled with nvcc; the workstation has no CUDA compiler, and its
       gcc 15 is too new for CUDA 12.4. Same formula, only slower (a few ms per step).
How it connects: copied to $SANDBOX/shims/fused_ssim.py; train_difix3d.sh puts $SANDBOX/shims on
       PYTHONPATH. The Difix3D code itself is not modified. Recorded as a deviation in the report.
"""

import torch
import torch.nn.functional as F

_C1 = 0.01 ** 2
_C2 = 0.03 ** 2


def _window(channels, device, dtype, size=11, sigma=1.5):
    """Separable Gaussian window as a depthwise conv kernel of shape (C, 1, size, size)."""
    x = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def fused_ssim(img1, img2, padding="same", train=True):
    """Mean SSIM of two (B, C, H, W) image batches in [0, 1]. `train` is accepted and ignored."""
    del train
    c = img1.shape[1]
    w = _window(c, img1.device, img1.dtype)
    pad = w.shape[-1] // 2 if padding == "same" else 0

    def blur(t):
        return F.conv2d(t, w, padding=pad, groups=c)

    mu1, mu2 = blur(img1), blur(img2)
    s11 = blur(img1 * img1) - mu1 ** 2
    s22 = blur(img2 * img2) - mu2 ** 2
    s12 = blur(img1 * img2) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + _C1) * (2 * s12 + _C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + _C1) * (s11 + s22 + _C2))
    return ssim_map.mean()
