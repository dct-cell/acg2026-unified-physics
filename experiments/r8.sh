#!/usr/bin/env bash
# Round 8 on the 8xA100 server, after r7: the studio clips the review of r7 asked to redo, and the
# compilation again (renders/r8/film.mp4).
#   trampoline     the sheet is taut canvas now: a soft elastic one carried the water down and threw
#                  it back up in one piece; no duck (a light body in shallow slosh, see below)
#   viscosity      honey alone (nu = 3e-2 m^2/s, slumping for the whole clip) at 1920x1080, instead
#                  of the grid of four materials that were done within a quarter of a second
#   dam_obstacles  ends at 3.5 s: later, in the dying slosh, a duck rolls over and keeps rolling (the
#                  water slides freely along bodies: nothing damps a light body's turning). No new
#                  simulation: r7's frames are copied and the clip encoded again
# The balloon comes from renders/final, the backyard, buoyancy and the dam break's particles from
# renders/r7. From the repository root, once r7 is done:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" nohup bash experiments/r8.sh > renders/r8.log 2>&1 &
#
# ~1.5 h with the GPUs to itself. Interrupted? Run it again.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUTHOR=${AUTHOR:-Your Name}
SAMPLES=${SAMPLES:-256}
SIMS=out/r8
OUT=renders/r8
VIDEO=(--res 1920 1080 --gpus 8 --device CUDA)
STUDIO=experiments/looks/final_studio.json
mkdir -p "$SIMS" "$OUT/logs"
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
for f in renders/final/balloon.mp4 renders/final/balloon_particles renders/r7/backyard.mp4 renders/r7/buoyancy.mp4 \
         renders/r7/dam_obstacles renders/r7/dam_particles out/r7/dam_obstacles/scene.json; do
    [ -e "$f" ] || { echo "$f is missing: run r7 (and the final balloon) first"; exit 1; }
done

simulate() {  # name scene "build arguments" frames: the simulation, unless it finished before
    local name=$1 scene=$2 sets=$3 frames=$4
    if [ -f "$(printf '%s/%s/frames/%05d.npz' "$SIMS" "$name" $((frames - 1)))" ]; then
        echo "$name: simulated before"
        return 0
    fi
    rm -rf "${SIMS:?}/$name"
    # shellcheck disable=SC2086  # the build arguments are words
    $PY scripts/sim.py "$scene" --set $sets --precision f64 --frames "$frames" --out "$SIMS/$name"
}
(export CUDA_VISIBLE_DEVICES=0; simulate trampoline scenes/trampoline.py "radius=0.0015" 300) \
    > "$OUT/logs/sim_trampoline.log" 2>&1 &
p_tramp=$!
(export CUDA_VISIBLE_DEVICES=1; simulate viscosity_honey scenes/viscosity.py "radius=0.002 material=\"honey\"" 480) \
    > "$OUT/logs/sim_viscosity_honey.log" 2>&1 &
p_honey=$!

# the dam break: its shot list into r7's simulation, r7's frames reused for the shorter clip
$PY scripts/sim.py scenes/dam_obstacles.py --set radius=0.002 --precision f64 --frames 0 --out out/r7/dam_obstacles
[ -d "$OUT/dam_obstacles" ] || cp -r renders/r7/dam_obstacles "$OUT/dam_obstacles"
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 $PY scripts/make_video.py out/r7/dam_obstacles --shots --look "$STUDIO" \
    --samples "$SAMPLES" --res 1920 1080 --gpus 6 --device CUDA --out "$OUT/dam_obstacles" \
    2>&1 | tee "$OUT/logs/render_dam_obstacles.log"

wait "$p_tramp" || { echo "simulation trampoline failed: see $OUT/logs/sim_trampoline.log"; exit 1; }
wait "$p_honey" || { echo "simulation viscosity_honey failed: see $OUT/logs/sim_viscosity_honey.log"; exit 1; }
echo "simulations done $(date)"
for name in trampoline viscosity_honey; do
    $PY scripts/make_video.py "$SIMS/$name" --shots --look "$STUDIO" --samples "$SAMPLES" "${VIDEO[@]}" \
        --out "$OUT/$name" 2>&1 | tee "$OUT/logs/render_$name.log"
done
$PY scripts/compile_film.py --balloon renders/final/balloon --backyard renders/r7/backyard \
    --particles renders/final/balloon_particles --split balloon:impact \
    --clip dam_obstacles="$OUT/dam_obstacles" --extra-split dam_obstacles:collapse=renders/r7/dam_particles \
    --clip buoyancy=renders/r7/buoyancy --clip trampoline="$OUT/trampoline" --clip viscosity="$OUT/viscosity_honey" \
    --author "$AUTHOR" --out "$OUT/film.mp4" 2>&1 | tee "$OUT/logs/film.log"
echo "=== r8 done $(date): $OUT/{dam_obstacles,trampoline,viscosity_honey,film}.mp4"
