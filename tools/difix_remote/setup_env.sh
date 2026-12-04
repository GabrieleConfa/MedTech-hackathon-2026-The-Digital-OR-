#!/usr/bin/env bash
# setup_env.sh - Step 1: clone Difix3D and build its Python environment INSIDE the sandbox.
#
# What:  1. a tiny bootstrap venv (system python3) that only holds `uv`;
#        2. `uv` downloads a standalone CPython 3.10 into $SANDBOX/python (the system only has
#           Python 3.14, and Difix pins 2024 packages - transformers 4.38, diffusers 0.25.1,
#           huggingface-hub 0.25.1 - that have no 3.14 wheels);
#        3. $SANDBOX/venv with PyTorch 2.5.1 + CUDA 12.4 (runs on the 13.2 driver, supports
#           Ada sm_89), the matching xformers 0.0.28.post3, and the README's requirements.txt
#           with torch/torchvision/xformers held at those versions by a constraints file;
#        4. git clone https://github.com/nv-tlabs/Difix3D (approved by the user).
# Why:   README setup is `pip install -r requirements.txt`; requirements.txt leaves torch,
#        torchvision and xformers unpinned, which would otherwise pull the newest builds.
# How:   copied to $SANDBOX/scripts and started with nohup by the laptop; log in
#        $SANDBOX/logs/setup_env.log. No sudo, no system packages, nothing outside the sandbox.
set -euo pipefail
source "$(dirname "$0")/sandbox_env.sh"
mkdir -p "$TMPDIR" "$SANDBOX/cache"
cd "$SANDBOX"

echo "== 1. bootstrap venv with uv"
python3 -m venv "$SANDBOX/bootstrap"
manifest_add folder "$SANDBOX/bootstrap" "venv holding uv only"
"$SANDBOX/bootstrap/bin/pip" install --quiet uv
UV="$SANDBOX/bootstrap/bin/uv"
"$UV" --version

echo "== 2. standalone Python 3.10 inside the sandbox"
"$UV" python install 3.10
manifest_add folder "$SANDBOX/python" "standalone CPython 3.10 (uv)"
"$UV" venv --python 3.10 "$VENV"
manifest_add folder "$VENV" "Difix venv (Python 3.10)"
manifest_add folder "$SANDBOX/cache" "pip/uv/hf/torch/triton/nv caches"
PY="$VENV/bin/python"

echo "== 3. clone Difix3D"
git clone --depth 1 https://github.com/nv-tlabs/Difix3D "$REPO_DIR"
manifest_add folder "$REPO_DIR" "git clone nv-tlabs/Difix3D ($(git -C "$REPO_DIR" rev-parse --short HEAD))"

echo "== 4. PyTorch 2.5.1 + CUDA 12.4, xformers"
"$UV" pip install --python "$PY" torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu124
"$UV" pip install --python "$PY" xformers==0.0.28.post3 --index-url https://download.pytorch.org/whl/cu124
cat > "$SANDBOX/constraints.txt" <<'EOF'
torch==2.5.1
torchvision==0.20.1
xformers==0.0.28.post3
numpy<2
EOF
manifest_add file "$SANDBOX/constraints.txt" "keeps torch/xformers at the CUDA 12.4 builds"

echo "== 5. README requirements (pins kept as the repo lists them)"
"$UV" pip install --python "$PY" -r "$REPO_DIR/requirements.txt" -c "$SANDBOX/constraints.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match

echo "== 6. check"
"$PY" - <<'EOF'
import torch, diffusers, transformers, huggingface_hub, peft, xformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("diffusers", diffusers.__version__, "transformers", transformers.__version__,
      "hf_hub", huggingface_hub.__version__, "peft", peft.__version__, "xformers", xformers.__version__)
EOF
du -sh "$SANDBOX"
echo "SETUP_DONE"
