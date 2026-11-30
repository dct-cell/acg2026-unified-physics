#!/usr/bin/env bash
# Round 0 on the 8xA100 server, from the repository root:
#
#   export BLENDER=/user/ltz3703/tools/blender-4.2.23-linux-x64/blender
#   bash experiments/r0.sh
#
# 1. capacity: time, GPU memory and frame size at the target resolutions (40 frames each), and the
#    water surface of the exported frames as the final look makes it: reconstruction time, PLY size
# 2. looks: A/B of the render fixes on the existing simulations out/balloon (r = 1.5 mm, tub)
#    and out/backyard_hr (r = 3 mm)
# Everything to look at ends up in renders/ab/r0 (a few MB): copy that folder back.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=renders/ab/r0
$PY scripts/fetch_assets.py --check || exit 1  # the scenes' props, skies and textures must be there
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
mkdir -p "$OUT/capacity"
{ date; hostname; nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv; free -g; df -h . /tmp; nproc; } \
    > "$OUT/system.txt" 2>&1

pids=()
run() {  # gpu name scene frames export-frames [sim.py arguments...]
    local gpu=$1 name=$2 scene=$3 frames=$4 export=$5
    shift 5
    CUDA_VISIBLE_DEVICES=$gpu $PY scripts/sim.py "scenes/$scene.py" --frames "$frames" --export "$export" \
        --out "out/r0_$name" "$@" > "$OUT/capacity/$name.log" 2>&1 &
    pids+=($!)
}
run 0 balloon_r1.0_f64 balloon 40 38:40 --set radius=0.001 tub_depth=0.24 --precision f64
run 1 balloon_r1.0_f32 balloon 40 38:40 --set radius=0.001 tub_depth=0.24
run 2 balloon_r0.8_f64 balloon 40 38:40 --set radius=0.0008 tub_depth=0.24 --precision f64
run 3 backyard_r2.0_f64 backyard 360 358:360 --set radius=0.002 --precision f64
run 4 backyard_r1.5_f64 backyard 360 358:360 --set radius=0.0015 --precision f64
( while true; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; sleep 10; done ) \
    > "$OUT/capacity/gpu_memory.txt" 2>&1 &
monitor=$!
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
kill "$monitor" 2>/dev/null || true
grep -h "done:" "$OUT"/capacity/*.log > "$OUT/capacity/summary.txt" || true
for d in out/r0_*; do echo "$d $(du -sh "$d/frames" | cut -f1)"; done > "$OUT/capacity/export_size.txt"
[ $status -eq 0 ] || echo "a capacity run failed, see $OUT/capacity/*.log"

# the water surface of each run's two exported frames, as the final look makes it (the second frame's time
# is the one without Taichi's compilation)
pids=()
gpu=0
for d in out/r0_*; do
    last=$(ls "$d"/frames/*.npz 2>/dev/null | sort | tail -1 || true)
    [ -n "$last" ] || continue  # the run failed before it exported anything
    scene=$(basename "$d" | cut -d_ -f2)  # out/r0_<scene>_<resolution>
    CUDA_VISIBLE_DEVICES=$gpu $PY render/reconstruct.py "$d" --out mesh_r0 --scene-surface \
        --look "experiments/looks/final_$scene.json" --force > "$OUT/capacity/recon_${d#out/r0_}.log" 2>&1 &
    pids+=($!)
    gpu=$(( (gpu + 1) % 8 ))
done
for p in "${pids[@]}"; do wait "$p" || echo "a reconstruction failed, see $OUT/capacity/recon_*.log"; done
for d in out/r0_*; do
    echo "$d: $(grep -h '\[recon\]' "$OUT/capacity/recon_${d#out/r0_}.log" | tail -1)  PLY $(du -h "$(ls "$d"/mesh_r0/*.ply | tail -1)" | cut -f1)"
done > "$OUT/capacity/recon_summary.txt"

$PY scripts/abtest.py experiments/r0_looks.json --gpus 8
mkdir -p "$OUT/looks"
cp renders/ab/r0_looks/*.jpg renders/ab/r0_looks/summary.txt "$OUT/looks/"
echo "done: copy $OUT back"
