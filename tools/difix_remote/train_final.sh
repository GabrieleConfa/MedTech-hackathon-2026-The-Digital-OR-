#!/usr/bin/env bash
# train_final.sh - sala_final_v1: both retraining runs in one nohup job (sequential, one GPU).
#
# What:  A. "retrained, no Difix", FULL resolution (1920x1080, data_factor 1): the cleaned
#           checkpoint (step 15,000) continues to step 30,000; Difix is not even loaded (NO_DIFIX=1).
#        B. "retrained with Difix" (VISUAL ONLY): the cleaned checkpoint continues to step 25,000 at
#           960x540 (data_factor 2, the size Difix3D is designed for and the only one where training
#           plus the Difix model fit in 20 GB), Difix rounds at 15,000 / 17,500 / 20,000 / 22,500 on
#           off-path target views (see train_launcher.py).
#        Both: split = teammate's (every 8th frame held out), metric world space, eval on the
#        held-out frames at the start and the end, checkpoint at the end.
# Why:   the best plain splat (A) and the Difix-distilled variant (B) for the final data.
# How:   log logs/train_final.log; outputs outputs/final_A_fullres, outputs/final_B_difix.
set -euo pipefail
source "${DIFIX_SANDBOX:-$HOME/difix_sandbox}/scripts/sandbox_env.sh"
cd "$SANDBOX"
PY="$VENV/bin/python"; D="$SANDBOX/data/final"; CK="$SANDBOX/data/ckpt_14999_st_gentle_final.pt"

if [ ! -d "$D/images_2" ]; then
  "$PY" - <<'EOF'
from pathlib import Path
from PIL import Image
import os; src = Path(os.environ["SANDBOX"]) / "data/final/images"; dst = src.parent / "images_2"
dst.mkdir()
for p in sorted(src.iterdir()):
    im = Image.open(p); im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(dst / p.name, quality=95)
print(len(list(dst.iterdir())), "half-size frames")
EOF
  manifest_add folder "$D/images_2" "half-size copies of the final frames"
fi

gpu_check() {
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  echo "GPU free memory: ${free_mb} MiB"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  if [ "$free_mb" -lt 12000 ]; then echo "GPU has less than 12 GB free: stopping (ask the user)"; exit 3; fi
}

echo "== A. full resolution, no Difix"; gpu_check
manifest_add folder "$SANDBOX/outputs/final_A_fullres" "final: retrained full-res, no Difix"
NO_DIFIX=1 PYTHONPATH="$SANDBOX/shims" "$PY" scripts/train_launcher.py default \
  --data_dir "$D" --data_factor 1 --result_dir "$SANDBOX/outputs/final_A_fullres" \
  --no-normalize-world-space --test_every 8 --ckpt "$CK" \
  --max_steps 30000 --fix_steps 99999 --eval_steps 15000 30000 --save_steps 30000
echo A_DONE

echo "== B. half resolution, with Difix rounds"; gpu_check
manifest_add folder "$SANDBOX/outputs/final_B_difix" "final: retrained with Difix (VISUAL ONLY)"
PYTHONPATH="$SANDBOX/shims" "$PY" scripts/train_launcher.py default \
  --data_dir "$D" --data_factor 2 --result_dir "$SANDBOX/outputs/final_B_difix" \
  --no-normalize-world-space --test_every 8 --ckpt "$CK" \
  --max_steps 25000 --fix_steps 15000 17500 20000 22500 --eval_steps 15000 25000 --save_steps 25000
echo B_DONE
du -sh "$SANDBOX"
echo TRAIN_FINAL_DONE
