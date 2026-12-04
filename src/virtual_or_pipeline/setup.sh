#!/usr/bin/env bash
# Sets up everything for the video -> .ply pipeline. Once only, needs internet (~16 GB).
#   ./setup.sh [large|base|small|off]     Depth Anything V2 model (default large)
#
#   1. checks system, GPU, driver and disk space
#   2. adapts pixi.toml to the GPU (TORCH_CUDA_ARCH_LIST, to compile fused-ssim)
#   3. creates the pixi "gpu" environment in .pixi/ (~14 GB)
#   4. downloads the gsplat v1.5.3 scripts and Depth Anything V2 into third_party/
#   5. tests everything on the GPU
# It can be run again: it skips what is already done.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
M="${1:-large}"
case "$M" in large | base | small | off) ;; *) echo "usage: ./setup.sh [large|base|small|off]"; exit 1 ;; esac

fail() { echo "ERROR: $*" >&2; exit 1; }
warn() { echo "WARNING: $*" >&2; }
gpu() { pixi run -e gpu --frozen "$@"; }

echo "== 1. System"
[[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || fail "Linux x86_64 is needed (found $(uname -s) $(uname -m))"
command -v pixi >/dev/null || fail "pixi is missing. Install it with:
  curl -fsSL https://pixi.sh/install.sh | sh
then reopen the terminal and run ./setup.sh again"
command -v curl >/dev/null || fail "curl is missing: sudo apt install curl"
command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: an NVIDIA GPU and its driver are needed"
IFS=',' read -r NAME CC DRIVER MEM < <(nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total \
  --format=csv,noheader,nounits | head -1)
NAME="$(echo $NAME)"; CC="$(echo $CC)"; DRIVER="$(echo $DRIVER)"; MEM="$(echo $MEM)"
echo "pixi $(pixi --version | awk '{print $2}') | GPU $NAME (compute capability $CC, $(((MEM + 512) / 1024)) GB) | driver $DRIVER"
(( ${DRIVER%%.*} >= 575 )) || fail "NVIDIA driver $DRIVER is too old: CUDA 12.9 needs at least 575"
(( MEM >= 7500 )) || warn "GPU with less than 8 GB: use --max-side 1920 --cap-max 500000 in the pipeline"
[[ "${CC%%.*}" -ge 7 ]] || warn "GPU older than the RTX 20xx series: not tested, it may not work"
FREE=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
(( FREE >= 20 )) || warn "only $FREE GB free here: ~16 GB are needed for environment and weights, plus ~3 GB per video"

echo "== 2. pixi.toml for this GPU"
ARCH="$(sed -n 's/^TORCH_CUDA_ARCH_LIST = "\([^"]*\)".*/\1/p' pixi.toml)"
if [[ "$ARCH" == "$CC" ]]; then
  echo "TORCH_CUDA_ARCH_LIST = $CC: already right"
elif [[ -d .pixi/envs/gpu ]]; then
  fail "the environment already exists but fused-ssim is compiled for $ARCH and this GPU is $CC.
Delete .pixi/ and run ./setup.sh again"
else
  sed -i "s/^TORCH_CUDA_ARCH_LIST = \"[^\"]*\"/TORCH_CUDA_ARCH_LIST = \"$CC\"/" pixi.toml
  echo "TORCH_CUDA_ARCH_LIST: $ARCH -> $CC"
fi

echo "== 3. pixi \"gpu\" environment (the first time it downloads ~14 GB and compiles fused-ssim: 10-30 min)"
pixi install -e gpu --frozen

echo "== 4. gsplat scripts and Depth Anything V2"
if [[ ! -f third_party/gsplat/examples/simple_trainer.py ]]; then
  gpu git clone --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git third_party/gsplat
else
  echo "gsplat: already there"
fi
if [[ "$M" != off ]]; then
  gpu tools/v2/download_depth.sh "$M"
else
  echo "Depth Anything: skipped (run the pipeline with --depth off)"
fi

echo "== 5. Test"
COLMAP_INFO="$(gpu colmap help 2>&1 || true)"
if [[ "$COLMAP_INFO" == *"with CUDA"* ]]; then
  echo "COLMAP with CUDA: ok"
else
  warn "COLMAP without CUDA: it works, but much slower"
fi
if gpu ffmpeg -v error -init_hw_device vulkan -f lavfi -i nullsrc=s=64x64:d=0.04 -f null - 2>/dev/null; then
  echo "ffmpeg with Vulkan: ok (iPhone HDR videos supported)"
else
  warn "ffmpeg cannot find Vulkan: HDR videos (iPhone) cannot be converted.
  Install the Vulkan support of the NVIDIA driver (Ubuntu: sudo apt install libvulkan1 and the
  libnvidia-gl-<driver version> package), or film the videos with HDR off"
fi
gpu python - <<'PYEOF'
import cv2
import torch
import gsplat
from fused_ssim import fused_ssim
from gsplat import rasterization
from pycolmap import SceneManager  # noqa: F401  (rmbrualla's pycolmap, the one gsplat uses)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
d = "cuda"
print("torch", torch.__version__, "| gsplat", gsplat.__version__, "| CUDA:", torch.cuda.get_device_name(0))
a, b = torch.rand(1, 3, 64, 64, device=d), torch.rand(1, 3, 64, 64, device=d)
float(fused_ssim(a, b))
n = 100
means = torch.randn(n, 3, device=d) * 0.3 + torch.tensor([0, 0, 3.0], device=d)
quats = torch.nn.functional.normalize(torch.randn(n, 4, device=d), dim=-1)
rasterization(means, quats, torch.full((n, 3), 0.05, device=d), torch.full((n,), 0.8, device=d),
              torch.rand(n, 3, device=d), torch.eye(4, device=d)[None],
              torch.tensor([[50, 0, 32], [0, 50, 32], [0, 0, 1.0]], device=d)[None], 64, 64)
# LPIPS weights (alex network, ~250 MB in ~/.cache/torch): used by the training evaluation
LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
print("fused-ssim, gsplat rasterization and LPIPS on the GPU: ok")
PYEOF

echo
echo "Ready. Quick test (see requirements.txt):"
echo "  ./pipeline_v2_processed.sh /path/to/video.mp4 7000 2 --name test --max-side 1920"
