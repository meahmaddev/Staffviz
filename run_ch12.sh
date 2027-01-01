#!/usr/bin/env bash
# Pilot 1 on the channel 12 clip:  ./run_ch12.sh /workspace/ch12.mp4
set -euo pipefail
cd "$(dirname "$0")"
[ -d /venv/main/bin ] && export PATH="/venv/main/bin:$PATH"
VIDEO="${1:?Video ka path dein, maslan: ./run_ch12.sh /workspace/ch12.mp4}"
START="2026-11-18T15:00:54+05:00"   # the camera clock in the first frame of the clip

python -m staffviz.pilots.workstation.run --config config/ch12_test.yaml --video "$VIDEO" --start "$START" --out output
python -m staffviz.evaluate --events output/events.jsonl --labels labels/ch12_clip.csv --start "$START"
