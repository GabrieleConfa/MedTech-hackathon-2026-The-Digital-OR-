#!/usr/bin/env bash
# run_difix.sh - run difix_infer.py inside the sandbox with every cache redirected.
#
# What:  sources sandbox_env.sh (caches, TMPDIR, manifest helper), checks the GPU is not busy
#        (rule 4: stop below ~12 GB free), records the output folder in the manifest, and runs
#        difix_infer.py with the sandbox venv. All arguments are passed through.
# Why:   one entry point, so no remote command ever runs without the cache redirection.
# How:   started from the laptop with nohup; e.g.
#          nohup bash scripts/run_difix.sh --model nvidia/difix --images Difix3D/assets/example_input.png \
#                --out outputs/smoke_difix > logs/smoke_difix.log 2>&1 &
set -euo pipefail
source "$(dirname "$0")/sandbox_env.sh"
cd "$SANDBOX"

# Rule 4: report other GPU users and free memory; refuse to run when < 12 GB are free.
free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
echo "GPU free memory: ${free_mb} MiB"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
if [ "$free_mb" -lt 12000 ]; then echo "GPU has less than 12 GB free: stopping (ask the user)"; exit 3; fi

# Record the output folder (the argument after --out) before creating it.
out=""; prev=""
for a in "$@"; do [ "$prev" = "--out" ] && out="$a"; prev="$a"; done
[ -n "$out" ] && manifest_add folder "$SANDBOX/$out" "difix_infer.py output ($*)"

"$VENV/bin/python" "$SANDBOX/scripts/difix_infer.py" "$@"
echo "RUN_DONE"
