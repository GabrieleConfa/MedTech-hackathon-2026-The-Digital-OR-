#!/usr/bin/env bash
# v1 pipeline: video -> COLMAP -> gsplat -> .ply, in the pixi "gpu" environment.
#   ./pipeline.sh VIDEO STEPS FPS [options]        help: ./pipeline.sh -h
#   e.g. ./pipeline.sh videos/room.mp4 7000 3
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
args=("$@")
# the video can be given relative to the folder you launch from
if [[ $# -ge 1 && "$1" != -* ]]; then args[0]="$(realpath -m "$1")"; fi
cd "$DIR"
exec pixi run -e gpu --frozen python tools/pipeline.py "${args[@]}"
