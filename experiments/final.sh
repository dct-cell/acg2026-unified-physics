#!/usr/bin/env bash
# The final renders on the 8xA100 server (after r2, ideally after r4): every shot of both scenes at
# 1920x1080 with high samples and its sound, the split-screen shot as particles, and the compilation.
# From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" bash experiments/final.sh
#
# Interrupted? Run it again: finished frames are kept. Results: renders/final/{balloon,backyard,film}.mp4
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUTHOR=${AUTHOR:-Your Name}
SAMPLES=${SAMPLES:-512}
VIDEO=(--res 1920 1080 --gpus 8 --device CUDA)
mkdir -p renders/final
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
source experiments/final_sims.sh
refresh_render_settings  # shots and looks as the scenes have them now (no new simulation)
for s in balloon backyard; do
    $PY scripts/make_video.py "out/${s}_final" --shots --look "experiments/looks/final_$s.json" --samples "$SAMPLES" \
        "${VIDEO[@]}" --out "renders/final/$s" 2>&1 | tee "renders/final/make_video_$s.log"
done
$PY scripts/make_video.py out/balloon_final --shots impact --look experiments/looks/particles.json --samples 128 \
    "${VIDEO[@]}" --out renders/final/balloon_particles 2>&1 | tee renders/final/make_video_particles.log
$PY scripts/compile_film.py --balloon renders/final/balloon --backyard renders/final/backyard \
    --particles renders/final/balloon_particles --split balloon:impact --author "$AUTHOR" \
    --out renders/final/film.mp4 2>&1 | tee renders/final/film.log
echo "done: renders/final/balloon.mp4, backyard.mp4, film.mp4"
