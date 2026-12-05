#!/usr/bin/env bash
# Round 10 on the 8xA100 server, after r9: the dam break is over in a second, so it is shown again,
# slowly. The scene is simulated at 240 frames per second instead of 60 (the solver takes the same
# number of substeps per second, so the water is the same): the clip is every fourth frame, as
# before, and the replay every second one, four times slower than real time, with its own frames
# rather than repeats of the clip's. A card introduces it, and the simulation / render split screen
# moves to the replay, where it is easiest to read.
#
# Everything else is r9's and r7's: the balloon, the backyard and the buoyancy clips go in as they
# are, except that the compilation leaves the last five seconds of the balloon out (its own file and
# its split screen keep them: there the point is that the water does come back to rest).
# From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" nohup bash experiments/r10.sh > renders/r10.log 2>&1 &
#
# ~45 min with the GPUs to itself. Interrupted? Run it again: finished frames are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUTHOR=${AUTHOR:-Your Name}
SAMPLES=${SAMPLES:-256}
SIM=out/r10/dam_obstacles
OUT=renders/r10
VIDEO=(--res 1920 1080 --gpus 8 --device CUDA)
STUDIO=experiments/looks/final_studio.json
mkdir -p "$OUT/logs"
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
for f in renders/r9/balloon.mp4 renders/r9/balloon_particles renders/r9/backyard.mp4 renders/r7/buoyancy.mp4; do
    [ -e "$f" ] || { echo "$f is missing: run r9 (and r7) first"; exit 1; }
done

if [ -f "$SIM/frames/00712.npz" ]; then  # the last frame the shots export (the run writes no 719)
    echo "dam break: simulated before"
else
    rm -rf "${SIM:?}"
    $PY scripts/sim.py scenes/dam_obstacles.py --set radius=0.002 fps=240 --precision f64 \
        --frames 720 --export shots --out "$SIM" 2>&1 | tee "$OUT/logs/sim_dam.log"
fi
$PY scripts/make_video.py "$SIM" --shots collapse slosh --look "$STUDIO" --samples "$SAMPLES" \
    "${VIDEO[@]}" --out "$OUT/dam_obstacles" 2>&1 | tee "$OUT/logs/render_dam.log"
$PY scripts/make_video.py "$SIM" --shots replay --look "$STUDIO" --samples "$SAMPLES" \
    "${VIDEO[@]}" --out "$OUT/dam_replay" 2>&1 | tee "$OUT/logs/render_replay.log"
$PY scripts/make_video.py "$SIM" --shots replay --look experiments/looks/particles.json --samples 128 \
    "${VIDEO[@]}" --out "$OUT/dam_replay_particles" 2>&1 | tee "$OUT/logs/render_replay_particles.log"
$PY scripts/compile_film.py --balloon renders/r9/balloon --backyard renders/r9/backyard \
    --particles renders/r9/balloon_particles --split balloon:jet \
    --clip dam_obstacles="$OUT/dam_obstacles" \
    --clip dam_replay="$OUT/dam_replay" --extra-split dam_replay:replay="$OUT/dam_replay_particles" \
    --clip buoyancy=renders/r7/buoyancy \
    --shorten balloon=5 \
    --author "$AUTHOR" --out "$OUT/film.mp4" 2>&1 | tee "$OUT/logs/film.log"
echo "=== r10 done $(date): $OUT/{dam_obstacles,dam_replay}.mp4 and $OUT/film.mp4"
