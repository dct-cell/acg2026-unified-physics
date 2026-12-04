#!/usr/bin/env bash
# Round 9 on the 8xA100 server, after r7: the review's camera and length changes.
#   balloon    simulated again, to 1800 frames (3.75 s): the jet falls back, its waves cross the tub
#              and die away. Two shots are added and the slow motion eases off (16x, 8x, 4x), so the
#              clip runs ~28 s instead of 15 s
#   backyard   the camera looks down by 16 degrees instead of 8, enough to see over the hammock's
#              near edge: the pool and the ducks floating in it are no longer hidden, and the whole
#              can stays in the frame while it pours. No new simulation: r7's frames, new settings
#   dam break  the slosh shot ends at 3 s (the rolling duck), r7's frames encoded again
#   particles  the impact and the jet as particles, for a split screen the divider crosses slowly
# From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" nohup bash experiments/r9.sh > renders/r9.log 2>&1 &
#
# The balloon simulation (~2 h on one GPU) runs while the other clips render on the rest. ~6 h with
# the GPUs to itself. Interrupted? Run it again: finished frames are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUTHOR=${AUTHOR:-Your Name}
SAMPLES=${SAMPLES:-256}
SIMS=out/r9
OUT=renders/r9
VIDEO=(--res 1920 1080 --gpus 8 --device CUDA)
STUDIO=experiments/looks/final_studio.json
mkdir -p "$SIMS" "$OUT/logs"
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
for f in out/r7/backyard/scene.json out/r7/dam_obstacles/scene.json renders/r7/dam_obstacles renders/r7/buoyancy.mp4; do
    [ -e "$f" ] || { echo "$f is missing: run r7 first"; exit 1; }
done

# the balloon again, on GPU 0, while everything else renders on GPUs 1-7
if [ -f "$SIMS/balloon/frames/01796.npz" ]; then
    echo "balloon: simulated before"
    sim_pid=
else
    rm -rf "${SIMS:?}/balloon"
    (export CUDA_VISIBLE_DEVICES=0
     $PY scripts/sim.py scenes/balloon.py --set radius=0.001 --precision f64 --frames 1800 \
         --export shots --out "$SIMS/balloon") > "$OUT/logs/sim_balloon.log" 2>&1 &
    sim_pid=$!
fi

rest() {  # name sim look out: a clip on GPUs 1-7 (the balloon has GPU 0)
    CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 $PY scripts/make_video.py "$2" --shots --look "$3" --samples "$SAMPLES" \
        --res 1920 1080 --gpus 7 --device CUDA --out "$4" 2>&1 | tee "$OUT/logs/render_$1.log"
}
# the scenes' current shots and cameras into r7's simulations (no new simulation)
$PY scripts/sim.py scenes/backyard.py --set radius=0.001 --precision f64 --frames 0 --out out/r7/backyard
$PY scripts/sim.py scenes/dam_obstacles.py --set radius=0.002 --precision f64 --frames 0 --out out/r7/dam_obstacles
rest backyard out/r7/backyard experiments/looks/final_backyard.json "$OUT/backyard"
[ -d "$OUT/dam_obstacles" ] || cp -r renders/r7/dam_obstacles "$OUT/dam_obstacles"
rest dam_obstacles out/r7/dam_obstacles "$STUDIO" "$OUT/dam_obstacles"

if [ -n "$sim_pid" ]; then
    wait "$sim_pid" || { echo "the balloon simulation failed: see $OUT/logs/sim_balloon.log"; exit 1; }
fi
echo "balloon simulation done $(date)"
$PY scripts/make_video.py "$SIMS/balloon" --shots --look experiments/looks/final_balloon.json \
    --samples "$SAMPLES" "${VIDEO[@]}" --out "$OUT/balloon" 2>&1 | tee "$OUT/logs/render_balloon.log"
$PY scripts/make_video.py "$SIMS/balloon" --shots impact jet --look experiments/looks/particles.json \
    --samples 128 "${VIDEO[@]}" --out "$OUT/balloon_particles" 2>&1 | tee "$OUT/logs/render_particles.log"
$PY scripts/compile_film.py --balloon "$OUT/balloon" --backyard "$OUT/backyard" \
    --particles "$OUT/balloon_particles" --split balloon:jet \
    --clip dam_obstacles="$OUT/dam_obstacles" --extra-split dam_obstacles:collapse=renders/r7/dam_particles \
    --clip buoyancy=renders/r7/buoyancy \
    --author "$AUTHOR" --out "$OUT/film.mp4" 2>&1 | tee "$OUT/logs/film.log"
echo "=== r9 done $(date): $OUT/{balloon,backyard,dam_obstacles}.mp4 and $OUT/film.mp4"
