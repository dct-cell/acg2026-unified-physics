#!/usr/bin/env bash
# Round 2 on the 8xA100 server: the physics at the final resolution, then the final simulations and
# everything the renders take from them. From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   bash experiments/r2.sh                       (BALLOON_R=0.001 BACKYARD_R=0.0015 by default, see
#                                                 final_sims.sh; give r4.sh and final.sh the same)
#
# 1. checks at the final resolution: the balloon bursts with the water keeping its shape
#    (tests/check_burst.py), the dart crosses a ball of water and flies on (tests/check_dart.py)
# 2. the final simulations, in double precision, exporting only the frames the shots show; beside
#    them, on r1's simulations (if they are there): whitewater, wet surfaces and bloom as they are
#    now, side by side with more whitewater, none, no wet surfaces and r1's bloom
# 3. per simulation: whitewater and wet maps (sequential passes), sound events, camera paths and a
#    storyboard of every shot; make_video.py reuses all of it (its stamps match)
# 4. the benchmarks on the frozen code (scripts/bench.py, alone on the machine: CPU timings too),
#    for the report: bench/results and bench/figs, also copied into renders/ab/r2/bench
# Everything to look at ends up in renders/ab/r2 (a few MB): copy that folder back.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=renders/ab/r2
source experiments/final_sims.sh
mkdir -p "$OUT"
$PY scripts/fetch_assets.py --check || exit 1  # the scenes' props, skies and textures must be there
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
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
recheck() {  # scene simulation radius frames: today's whitewater, wet surfaces and bloom on an r1 simulation
    local s=$1 sim=$2 r=$3 frames=$4
    [ -d "$sim/frames" ] || { echo "no $sim (made by r1.sh): nothing to check"; return 0; }
    $PY scripts/sim.py "scenes/$s.py" --set "radius=$r" --precision f64 --frames 0 --out "$sim" &&
        $PY render/wetmaps.py "$sim" &&
        $PY render/whitewater.py "$sim" --frames "$frames" --out whitewater_r2 --force &&
        $PY render/whitewater.py "$sim" --frames "$frames" --out whitewater_r2_more --force \
            --set whitewater.params.k_ta=1200 whitewater.params.k_wc=1200 &&
        rm -rf "renders/ab/r2_check_$s" &&
        $PY scripts/abtest.py "experiments/r2_check_$s.json" --gpus 1 &&
        mkdir -p "$OUT/check_$s" &&
        cp "renders/ab/r2_check_$s"/*.jpg "renders/ab/r2_check_$s/summary.txt" "$OUT/check_$s/"
}

bg 0 check_burst.log $PY tests/check_burst.py --radius "$BALLOON_R"
bg 1 check_dart.log $PY tests/check_dart.py --radius "$BALLOON_R"
bg 2 sim_balloon.log $PY scripts/sim.py "${BALLOON_SIM[@]}" --frames 640 --export shots --out out/balloon_final
bg 3 sim_backyard.log $PY scripts/sim.py "${BACKYARD_SIM[@]}" --frames 600 --export shots --out out/backyard_final
bg 4 check_balloon.log recheck balloon out/r1_balloon_fade 0.002 100:640
bg 5 check_backyard.log recheck backyard out/r1_backyard 0.003 42:600
waitall

gpu=0
for s in balloon backyard; do
    bg $gpu "whitewater_$s.log" $PY render/whitewater.py "out/${s}_final"
    bg $((gpu + 1)) "wet_$s.log" $PY render/wetmaps.py "out/${s}_final"
    gpu=$((gpu + 2))
done
waitall
for s in balloon backyard; do
    bg 0 "events_$s.log" $PY audio/events.py "out/${s}_final"
    bg 1 "camera_$s.log" $PY render/camera_track.py "out/${s}_final"
done
waitall
for s in balloon backyard; do
    $PY render/storyboard.py "out/${s}_final" --out "$OUT/storyboard_$s.png" --per-shot 5 > "$OUT/storyboard_$s.log" 2>&1
done
grep -h "done:" "$OUT"/sim_*.log > "$OUT/sim_summary.txt" 2>/dev/null
for s in balloon backyard; do echo "out/${s}_final $(du -sh "out/${s}_final/frames" | cut -f1)"; done > "$OUT/export_size.txt"
tail -n 3 "$OUT"/check_*.log "$OUT"/events_*.log > "$OUT/checks_summary.txt" 2>/dev/null
CUDA_VISIBLE_DEVICES=0 $PY scripts/bench.py all > "$OUT/bench.log" 2>&1 || echo "the benchmarks failed: see $OUT/bench.log"
mkdir -p "$OUT/bench" && cp -r bench/results bench/figs "$OUT/bench/"
echo "done: copy $OUT back"
