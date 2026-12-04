#!/usr/bin/env bash
# v2 "processed" pipeline: sharpest frames -> COLMAP -> uniform exposure, weights, depth
# -> gsplat with the v2 changes and cleanup -> diagnostics. pixi "gpu" environment.
#   ./pipeline_v2_processed.sh VIDEO STEPS FPS [options]
#   ./pipeline_v2_processed.sh data/FOLDER STEPS [options]    (reuses frames and COLMAP of a previous run)
#   e.g. ./pipeline_v2_processed.sh videos/room.mp4 7000 2 --max-side 1920
#   help: ./pipeline_v2_processed.sh -h        changes and parameters: docs/V2_CHANGES.md
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
args=("$@")
# video or folder can be given relative to the folder you launch from
if [[ $# -ge 1 && "$1" != -* ]]; then args[0]="$(realpath -m "$1")"; fi
cd "$DIR"
exec pixi run -e gpu --frozen python tools/v2/pipeline_v2.py "${args[@]}"
