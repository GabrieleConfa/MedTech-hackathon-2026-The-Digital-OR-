#!/usr/bin/env bash
# Downloads the Depth Anything V2 code and weights into third_party/, for the v2 pipeline.
#   ./tools/v2/download_depth.sh [small|base|large]      (default large, ~1.3 GB)
# Weight licenses: small = Apache 2.0; base and large = CC BY-NC 4.0 (non-commercial use only).
# The code runs in the pixi "gpu" environment as it is (torch, torchvision, opencv): nothing to install.
# To remove everything: delete third_party/Depth-Anything-V2
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
M="${1:-large}"
case "$M" in
  small) E=vits; H=Small ;;
  base)  E=vitb; H=Base ;;
  large) E=vitl; H=Large ;;
  *) echo "model: small, base or large"; exit 1 ;;
esac
R=third_party/Depth-Anything-V2
if [[ ! -d "$R" ]]; then
  git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2 "$R"
fi
mkdir -p "$R/checkpoints"
F="$R/checkpoints/depth_anything_v2_$E.pth"
if [[ ! -f "$F" ]]; then
  curl -L --fail -o "$F.part" "https://huggingface.co/depth-anything/Depth-Anything-V2-$H/resolve/main/depth_anything_v2_$E.pth"
  mv "$F.part" "$F"
fi
ls -la "$F"
echo "Ready: ./pipeline_v2_processed.sh ... --depth $M"
