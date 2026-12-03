#!/usr/bin/env bash
# Round 7 on the 8xA100 server: the backyard again (17 l, the camera pushing in and following the
# cascade, no set dressing), four studio scenes (a dam break against obstacles, bodies of different
# densities dropped into water, a ball of water on an elastic sheet, one blob as water, syrup, honey
# and slime) and the compilation with all of them. The balloon is neither simulated nor rendered
# again: its final renders (renders/final/balloon, renders/final/balloon_particles) go in as they are.
# From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" nohup bash experiments/r7.sh > renders/r7.log 2>&1 &
#
# One simulation per GPU, in double precision (the backyard ~1 h, the others minutes). The studio
# clips are rendered as soon as their simulations are done (1920x1080, the viscosity runs at 960x540
# for the grid), with the dam break's first shot as particles for a split screen; then the backyard,
# then renders/r7/film.mp4. ~5-6 hours with the GPUs to itself.
# Interrupted? Run it again: finished simulations and frames are kept; a simulation that did not
# finish starts again in an emptied folder (meshes and maps of an older run would be reused).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
AUTHOR=${AUTHOR:-Your Name}
SAMPLES=${SAMPLES:-256}
SIMS=out/r7
OUT=renders/r7
VIDEO=(--res 1920 1080 --gpus 8 --device CUDA)
STUDIO=experiments/looks/final_studio.json
mkdir -p "$SIMS" "$OUT/logs"
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
for f in renders/final/balloon.mp4 renders/final/balloon.edit.json renders/final/balloon_particles; do
    [ -e "$f" ] || { echo "$f is missing: the compilation takes the balloon from the final renders"; exit 1; }
done

# name|scene|build arguments|frames; the backyard first (GPU 0)
JOBS=(
    "backyard|scenes/backyard.py|radius=0.001|600"
    "dam_obstacles|scenes/dam_obstacles.py|radius=0.002|360"
    "buoyancy|scenes/buoyancy.py|radius=0.0025|480"
    "trampoline|scenes/trampoline.py|radius=0.0015|360"
    "viscosity_water|scenes/viscosity.py|radius=0.002 material=\"water\"|480"
    "viscosity_syrup|scenes/viscosity.py|radius=0.002 material=\"syrup\"|480"
    "viscosity_honey|scenes/viscosity.py|radius=0.002 material=\"honey\"|480"
    "viscosity_slime|scenes/viscosity.py|radius=0.002 material=\"slime\"|480"
)
simulate() {  # job: the simulation, unless it finished before
    local name scene sets frames last
    IFS='|' read -r name scene sets frames <<< "$1"
    last=$(printf '%s/%s/frames/%05d.npz' "$SIMS" "$name" $((frames - 1)))
    if [ -f "$last" ]; then echo "$name: simulated before"; return 0; fi
    rm -rf "${SIMS:?}/$name"
    # shellcheck disable=SC2086  # the build arguments are words
    $PY scripts/sim.py "$scene" --set $sets --precision f64 --frames "$frames" --out "$SIMS/$name"
}
pids=()
for k in "${!JOBS[@]}"; do
    name=${JOBS[$k]%%|*}
    (export CUDA_VISIBLE_DEVICES=$k; simulate "${JOBS[$k]}") > "$OUT/logs/sim_$name.log" 2>&1 &
    pids+=($!)
done
waitfor() {  # job indices: their simulations, or stop
    local k name failed=0
    for k in "$@"; do
        name=${JOBS[$k]%%|*}
        wait "${pids[$k]}" || { echo "simulation $name failed: see $OUT/logs/sim_$name.log"; failed=1; }
    done
    [ $failed = 0 ] || exit 1
}
render() {  # name look make_video options...: the clip of a simulation
    local name=$1 look=$2
    shift 2
    $PY scripts/make_video.py "$SIMS/$name" --shots --look "$look" --samples "$SAMPLES" "$@" --out "$OUT/$name" \
        2>&1 | tee "$OUT/logs/render_$name.log"
}

waitfor 1 2 3 4 5 6 7
echo "studio simulations done $(date)"
render dam_obstacles "$STUDIO" "${VIDEO[@]}"
$PY scripts/make_video.py "$SIMS/dam_obstacles" --shots collapse --look experiments/looks/particles.json --samples 128 \
    "${VIDEO[@]}" --out "$OUT/dam_particles" 2>&1 | tee "$OUT/logs/render_dam_particles.log"
render buoyancy "$STUDIO" "${VIDEO[@]}"
$PY experiments/buoyancy_check.py "$SIMS/buoyancy" | tee "$OUT/buoyancy_check.txt"
render trampoline "$STUDIO" "${VIDEO[@]}"
for m in water syrup honey slime; do
    render "viscosity_$m" "$STUDIO" --res 960 540 --gpus 8 --device CUDA
done
waitfor 0
echo "backyard simulation done $(date)"
render backyard experiments/looks/final_backyard.json "${VIDEO[@]}"
$PY scripts/compile_film.py --balloon renders/final/balloon --backyard "$OUT/backyard" \
    --particles renders/final/balloon_particles --split balloon:impact \
    --clip dam_obstacles="$OUT/dam_obstacles" --extra-split dam_obstacles:collapse="$OUT/dam_particles" \
    --clip buoyancy="$OUT/buoyancy" --clip trampoline="$OUT/trampoline" \
    --grid viscosity="$OUT/viscosity_water,$OUT/viscosity_syrup,$OUT/viscosity_honey,$OUT/viscosity_slime" \
    --author "$AUTHOR" --out "$OUT/film.mp4" 2>&1 | tee "$OUT/logs/film.log"
echo "=== r7 done $(date): $OUT/{backyard,dam_obstacles,buoyancy,trampoline}.mp4 and $OUT/film.mp4"
