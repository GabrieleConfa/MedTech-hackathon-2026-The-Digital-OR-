#!/usr/bin/env bash
# step2.sh - one nohup job: finish the weight downloads, smoke test, Difix on our renders, metrics.
#
# What:  1. resume nvidia/difix (plain huggingface_hub download resumes its .incomplete file);
#        2. download nvidia/difix_ref with hf_transfer (parallel connections; a stale partial
#           file from the stalled first attempt is removed first, hf_transfer cannot resume it);
#        3. smoke test on the repo's example images (smoke.sh);
#        4. plain Difix and reference-conditioned Difix (nearest real photo as reference) on the
#           10 uploaded renders of the cleaned splat;
#        5. PSNR / SSIM / LPIPS on the 4 held-out views (compare_metrics.py).
# Why:   one background job, checked by reading logs/step2.log (rule 6), no open SSH session.
set -euo pipefail
source "${DIFIX_SANDBOX:-$HOME/difix_sandbox}/scripts/sandbox_env.sh"
cd "$SANDBOX"
PY="$VENV/bin/python"

echo "== 1. resume nvidia/difix"
"$PY" -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/difix'))"
echo "== 2. nvidia/difix_ref (hf_transfer)"
find "$HF_HOME/hub/models--nvidia--difix_ref" -name "*.incomplete" -print -delete
HF_HUB_ENABLE_HF_TRANSFER=1 "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/difix_ref'))"
du -sh "$HF_HOME"

echo "== 3. smoke test"
bash scripts/smoke.sh

echo "== 4. Difix on the renders of the cleaned splat"
bash scripts/run_difix.sh --model nvidia/difix --images inputs/renders --out outputs/run_difix
bash scripts/run_difix.sh --model nvidia/difix_ref --images inputs/renders --refs inputs/photos --out outputs/run_difix_ref

echo "== 5. metrics"
manifest_add file "$SANDBOX/outputs/metrics.json" "PSNR/SSIM/LPIPS"
"$PY" scripts/compare_metrics.py
du -sh "$SANDBOX"
echo STEP2_DONE
