#!/usr/bin/env bash
# train_control.sh - control for Step 3: identical training without any Difix round (fix_steps 99999).
#
# What:  1. makes half-size copies of the frames (data/sala/images_2, 960x540, Lanczos):
#           Difix3D is designed for 960x540 and at full size the training plus the Difix model
#           would not fit the 20 GB GPU together;
#        2. checks the GPU (rule 4: stop if < 12 GB free);
#        3. runs train_launcher.py = Difix3D's trainer, continuing the cleaned checkpoint from
#           step 20,000 to 30,000, with 4 Difix rounds (20,000 / 22,500 / 25,000 / 27,500) on
#           off-path target views, evaluation on the 46 held-out real frames at 20,000 and 30,000,
#           and a checkpoint at 30,000.
# Why:   the result is a splat that looks better away from the walked path - VISUAL ONLY.
# How:   started with nohup from the laptop; log logs/train_difix3d.log; outputs in
#        outputs/train_control (all inside the sandbox).
set -euo pipefail
source "${DIFIX_SANDBOX:-$HOME/difix_sandbox}/scripts/sandbox_env.sh"
cd "$SANDBOX"
PY="$VENV/bin/python"

if [ ! -d data/sala/images_2 ]; then
  echo "== 1. half-size frames"
  "$PY" - <<'EOF'
from pathlib import Path
from PIL import Image
src, dst = Path("data/sala/images"), Path("data/sala/images_2")
dst.mkdir()
for p in sorted(src.iterdir()):
    im = Image.open(p)
    im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(dst / p.name, quality=95)
print(len(list(dst.iterdir())), "frames ->", dst)
EOF
  manifest_add folder "$SANDBOX/data/sala/images_2" "half-size copies of the frames (960x540)"
fi

echo "== 2. GPU check"
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "GPU free memory: ${free_mb} MiB"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
if [ "$free_mb" -lt 12000 ]; then echo "GPU has less than 12 GB free: stopping (ask the user)"; exit 3; fi

echo "== 3. train"
manifest_add folder "$SANDBOX/outputs/train_control" "control run: same training, Difix never runs (fix step 99999 > max_steps)"
PYTHONPATH="$SANDBOX/shims" "$PY" scripts/train_launcher.py default \
  --data_dir "$SANDBOX/data/sala" --data_factor 2 \
  --result_dir "$SANDBOX/outputs/train_control" --no-normalize-world-space --test_every 8 \
  --ckpt "$SANDBOX/data/ckpt_19999_st_gentle.pt" \
  --max_steps 30000 --fix_steps 99999 \
  --eval_steps 20000 30000 --save_steps 30000
ls -la outputs/train_control/ckpts
du -sh "$SANDBOX"
echo TRAIN_DONE
