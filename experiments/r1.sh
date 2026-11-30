#!/usr/bin/env bash
# Round 1 on the 8xA100 server, from the repository root (after r0, or on its own):
#
#   export BLENDER=/user/ltz3703/tools/blender-4.2.23-linux-x64/blender
#   bash experiments/r1.sh
#
# 1. fresh simulations with the fixed physics, in f64: the balloon at r = 2 mm (also with cohesion
#    fade) and the backyard at r = 3 mm (also with wall density); the dart check at r = 2 and 1 mm
# 2. whitewater and wet maps of the two base simulations
# 3. A/B of the surface treatments, droplets, whitewater, wet surfaces, caustics and motion blur
# Everything to look at ends up in renders/ab/r1 (a few MB): copy that folder back.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=renders/ab/r1
$PY scripts/fetch_assets.py --check || exit 1  # the scenes' props, skies and textures must be there
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
mkdir -p "$OUT"
pids=()
bg() {  # gpu log command...
    local gpu=$1 log=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu "$@" > "$OUT/$log" 2>&1 &
    pids+=($!)
}
waitall() {
    local status=0
    for p in "${pids[@]}"; do wait "$p" || status=1; done
    pids=()
    [ $status -eq 0 ] || echo "some jobs failed: see $OUT/*.log"
}

bg 0 sim_balloon.log $PY scripts/sim.py scenes/balloon.py --frames 640 --set radius=0.002 --precision f64 \
    --out out/r1_balloon
bg 1 sim_balloon_fade.log $PY scripts/sim.py scenes/balloon.py --frames 640 --set radius=0.002 --precision f64 \
    --param "fluid_cohesion_fade=[0.2,0.5]" --out out/r1_balloon_fade
bg 2 sim_backyard.log $PY scripts/sim.py scenes/backyard.py --frames 600 --set radius=0.003 --precision f64 \
    --out out/r1_backyard
bg 3 sim_backyard_wall.log $PY scripts/sim.py scenes/backyard.py --frames 600 --set radius=0.003 --precision f64 \
    --param fluid_wall_density=true --out out/r1_backyard_wall
bg 4 check_dart_2mm.log $PY tests/check_dart.py --radius 0.002
bg 5 check_dart_1mm.log $PY tests/check_dart.py --radius 0.001
waitall

bg 0 whitewater_balloon.log $PY render/whitewater.py out/r1_balloon
bg 1 whitewater_backyard.log $PY render/whitewater.py out/r1_backyard
bg 2 wet_balloon.log $PY render/wetmaps.py out/r1_balloon
bg 3 wet_backyard.log $PY render/wetmaps.py out/r1_backyard
waitall

$PY scripts/abtest.py experiments/r1_balloon.json --gpus 8
$PY scripts/abtest.py experiments/r1_backyard.json --gpus 8
for e in r1_balloon r1_backyard; do
    mkdir -p "$OUT/$e"
    cp renders/ab/$e/*.jpg renders/ab/$e/summary.txt "$OUT/$e/" 2>/dev/null
done
grep -h "done:" "$OUT"/sim_*.log > "$OUT/sim_summary.txt" 2>/dev/null
echo "done: copy $OUT back"
