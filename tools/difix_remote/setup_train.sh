#!/usr/bin/env bash
# setup_train.sh - Step 3: add the Difix3D gsplat trainer's packages to the sandbox venv.
#
# What:  1. switches the venv from torch 2.5.1 to torch 2.4.1 + CUDA 12.4 (with the matching
#           xformers 0.0.28.post1), because gsplat's prebuilt CUDA wheels stop at torch 2.4;
#        2. installs gsplat 1.5.3+pt24cu124 (prebuilt, no compiling) from the gsplat release;
#        3. installs examples/gsplat/requirements.txt of Difix3D except fused-ssim (needs nvcc;
#           replaced by shims/fused_ssim.py, same formula in plain PyTorch);
#        4. checks: gsplat's CUDA rasterizer runs a tiny scene, the shim matches torchmetrics'
#           SSIM, and the Difix pipeline still imports.
# Why:   no CUDA compiler on the workstation (and gcc 15 is too new for CUDA 12.4), so only
#        prebuilt binaries. Same venv, so the disk use grows by the new packages only.
# How:   started with nohup from the laptop; log logs/setup_train.log. Everything stays in the sandbox.
set -euo pipefail
source "${DIFIX_SANDBOX:-$HOME/difix_sandbox}/scripts/sandbox_env.sh"
cd "$SANDBOX"
UV="$SANDBOX/bootstrap/bin/uv"; PY="$VENV/bin/python"
CU=https://download.pytorch.org/whl/cu124

echo "== 1. torch 2.4.1 + cu124"
cat > "$SANDBOX/constraints.txt" <<'EOF'
torch==2.4.1
torchvision==0.19.1
xformers==0.0.28.post1
numpy<2
EOF
"$UV" pip install --python "$PY" torch==2.4.1 torchvision==0.19.1 xformers==0.0.28.post1 --index-url "$CU"

echo "== 2. gsplat 1.5.3 prebuilt for torch 2.4 / CUDA 12.4"
"$UV" pip install --python "$PY" -c constraints.txt \
  "gsplat @ https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl"

echo "== 3. trainer requirements (without fused-ssim)"
grep -v -E "fused-ssim|^\s*#|^\s*$" Difix3D/examples/gsplat/requirements.txt > "$TMPDIR/req_train.txt"
cat "$TMPDIR/req_train.txt"
"$UV" pip install --python "$PY" -r "$TMPDIR/req_train.txt" -c constraints.txt \
  --extra-index-url "$CU" --index-strategy unsafe-best-match
mkdir -p "$SANDBOX/shims"; cp "$SANDBOX/scripts/fused_ssim_shim.py" "$SANDBOX/shims/fused_ssim.py"
manifest_add folder "$SANDBOX/shims" "fused_ssim.py stand-in (pure PyTorch)"
manifest_add package "torch 2.4.1+cu124, xformers 0.0.28.post1, gsplat 1.5.3+pt24cu124, trainer requirements (venv)" "Step 3"

echo "== 4. checks"
PYTHONPATH="$SANDBOX/shims:$REPO_DIR/src" "$PY" - <<'EOF'
import torch, gsplat, xformers
from gsplat.rendering import rasterization
print("torch", torch.__version__, "gsplat", gsplat.__version__, "xformers", xformers.__version__)
n = 1000
means = torch.randn(n, 3, device="cuda") * 0.3 + torch.tensor([0, 0, 3.0], device="cuda")
quats = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1)
scales = torch.full((n, 3), 0.02, device="cuda"); opac = torch.full((n,), 0.8, device="cuda")
cols = torch.rand(n, 3, device="cuda"); K = torch.tensor([[300., 0, 160], [0, 300., 120], [0, 0, 1]], device="cuda")
img, alpha, _ = rasterization(means, quats, scales, opac, cols, torch.eye(4, device="cuda")[None], K[None], 320, 240)
print("gsplat rasterization OK", tuple(img.shape), "mean alpha", round(float(alpha.mean()), 3))
from fused_ssim import fused_ssim
from torchmetrics.functional.image import structural_similarity_index_measure as tm_ssim
a = torch.rand(1, 3, 128, 128, device="cuda"); b = (a + 0.05 * torch.randn_like(a)).clamp(0, 1)
print("SSIM shim", round(float(fused_ssim(a, b, padding="valid")), 5), "torchmetrics", round(float(tm_ssim(b, a, data_range=1.0)), 5))
from pipeline_difix import DifixPipeline
print("DifixPipeline import OK")
EOF
du -sh "$SANDBOX"
echo SETUP_TRAIN_DONE
