#!/usr/bin/env bash
# Round 4 on the 8xA100 server (after r2): every shot of both scenes at half resolution and low
# samples, with its sound, the split-screen shot as particles, and the compilation, to judge framing,
# looks and sound before the final renders. From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" bash experiments/r4.sh
#
# The water surfaces made here (mesh_final) are the final ones: the final renders reuse them.
# The videos end up in renders/ab/r4 (a few tens of MB): copy that folder back.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=renders/ab/r4
AUTHOR=${AUTHOR:-Your Name}
VIDEO=(--res 960 540 --gpus 8 --device CUDA)
mkdir -p "$OUT"
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
for s in balloon backyard; do
    $PY scripts/make_video.py "out/${s}_final" --shots --look "experiments/looks/final_$s.json" --samples 64 \
        "${VIDEO[@]}" --out "renders/preview/$s" 2>&1 | tee "$OUT/make_video_$s.log"
done
$PY scripts/make_video.py out/balloon_final --shots impact --look experiments/looks/particles.json --samples 32 \
    "${VIDEO[@]}" --out renders/preview/balloon_particles 2>&1 | tee "$OUT/make_video_particles.log"
$PY scripts/compile_film.py --balloon renders/preview/balloon --backyard renders/preview/backyard \
    --particles renders/preview/balloon_particles --split balloon:impact --author "$AUTHOR" \
    --out renders/preview/film.mp4 2>&1 | tee "$OUT/film.log"
cp renders/preview/balloon.mp4 renders/preview/backyard.mp4 renders/preview/film.mp4 "$OUT/"
echo "done: copy $OUT back"
