#!/usr/bin/env bash
# Round 6 on the 8xA100 server: candidates for the final simulations, side by side. Both scenes at
# the radii of experiments/final_sims.sh (1 mm), in double precision.
#
#   backyard, GPUs 3-7 (~25 min each, ~45 min with 17 l). B2 is the scene as committed: the can
#   showers ~9 l through its rose, water runs off the canvas (friction 0.08), the deck is wetted (wall
#   density, adhesion 0.15, friction 0.3), xsph 48, cohesion 0.15 (none in thin jets and filaments).
#   The others change one thing each against B2 (B9 two):
#     B1 canvas friction 0.3 (as the deck's)    B5 a deck the water does not wet (no wall density, friction 0.08)
#     B3 deck friction 0.15, adhesion 0.08      B6 cohesion 0.10
#     B4 xsph 12                                B7 17 l
#     B8 the whole face of the rose pours, slower (one wide column instead of jets from its holes)
#     B9 17 l on a deck the water does not wet (B5 and B7)
#   balloon, GPUs 0-2 (~80 min, every frame exported: ~85 GB each): W0 as committed (xsph 12, cohesion
#   0.15), W1 xsph 6 and cohesion 0.10, W2 xsph 3 and cohesion 0.06.
#
# Per candidate: whitewater and wet maps over the whole simulation (the final renders reuse them), a
# storyboard and experiments/r6_metrics.py. Then keyframe sheets (960x540, 128 samples; B2 also without
# the still-water smoothing and with twice the whitewater rates, the final look's being set for 1.5 mm;
# W0 also without the smoothing), preview videos (960x540, 32 samples: B2 and B7 whole, B1, B3, B5, B9
# from the slip on, in real time; W0 from the burst on, W1 and W2 from the impact on, in 8x slow motion)
# and one frame of each scene at 1920x1080 with 256 and 512 samples. About 5 hours, ~550 GB on disk.
# From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   nohup bash experiments/r6.sh > renders/r6.log 2>&1 &
#
# Interrupted? Run it again: finished simulations and files are kept. Everything to look at ends up
# in renders/ab/r6 (~250 MB): copy that folder back. Then experiments/r6_final.sh makes the final
# renders from the chosen pair.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=renders/ab/r6
SIMS=out/r6
source experiments/final_sims.sh  # BACKYARD_R, BALLOON_R: the final renders refuse simulations of other radii
mkdir -p "$OUT/logs" "$SIMS"
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
free_gb=$(df -Pk "$SIMS" | awk 'NR == 2 {print int($4 / 1e6)}')
[ "$free_gb" -ge 800 ] || { echo "only ${free_gb} GB free under $SIMS: this round needs ~550 GB"; exit 1; }

prepare() {  # candidate scene: whitewater and wet maps over every exported frame, storyboard
    local c=$1 s=$2
    $PY render/whitewater.py "$SIMS/$c" --look "experiments/looks/final_$s.json" &&
        $PY render/wetmaps.py "$SIMS/$c" &&
        $PY render/storyboard.py "$SIMS/$c" --out "$OUT/storyboard_$c.png" --per-shot 5
}
backyard() {  # candidate: simulation (unless finished), then prepare
    local c=$1 opts=() prm=()
    case $c in
        B1) prm=(fluid_cloth_friction=0.3) ;;
        B3) prm=(fluid_wall_friction=0.15 fluid_adhesion=0.08) ;;
        B4) prm=(xsph=12) ;;
        B5) prm=(fluid_wall_density=false fluid_wall_friction=0.08) ;;
        B6) prm=(fluid_cohesion=0.1) ;;
        B7) opts=(litres=17) ;;
        B8) opts=(rose_holes=false) ;;
        B9) opts=(litres=17); prm=(fluid_wall_density=false fluid_wall_friction=0.08) ;;
    esac
    if [ ! -f "$SIMS/$c/frames/00598.npz" ]; then
        $PY scripts/sim.py scenes/backyard.py --set "radius=$BACKYARD_R" ${opts[@]+"${opts[@]}"} \
            --param ${prm[@]+"${prm[@]}"} --precision f64 --frames 600 --export shots --out "$SIMS/$c" || return 1
    fi
    prepare "$c" backyard
}
balloon() {
    local c=$1 prm=()
    case $c in
        W1) prm=(xsph=6 fluid_cohesion=0.1) ;;
        W2) prm=(xsph=3 fluid_cohesion=0.06) ;;
    esac
    if [ ! -f "$SIMS/$c/frames/00639.npz" ]; then
        $PY scripts/sim.py scenes/balloon.py --set "radius=$BALLOON_R" --param ${prm[@]+"${prm[@]}"} \
            --precision f64 --frames 640 --out "$SIMS/$c" || return 1
    fi
    prepare "$c" balloon
}
spread() {  # function "gpus" candidates...: every GPU works through its share of the candidates in turn
    local fn=$1 k j c pids=()
    local -a gpus=($2)
    shift 2
    local -a cands=("$@")
    for k in "${!gpus[@]}"; do
        (
            export CUDA_VISIBLE_DEVICES=${gpus[$k]}
            for ((j = k; j < ${#cands[@]}; j += ${#gpus[@]})); do
                c=${cands[$j]}
                $fn "$c" > "$OUT/logs/$c.log" 2>&1 || echo "$c failed: see $OUT/logs/$c.log"
            done
        ) &
        pids+=($!)
    done
    wait "${pids[@]}"
}
preview() {  # candidate timeline gpus: a video at 960x540 with 32 samples
    local c=$1 s=backyard
    [[ $c == W* ]] && s=balloon
    $PY scripts/make_video.py "$SIMS/$c" --timeline "$2" --look "experiments/looks/final_$s.json" \
        --res 960 540 --samples 32 --gpus "$3" --device CUDA --out "renders/r6/$c" > "$OUT/logs/preview_$c.log" 2>&1 &&
        cp "renders/r6/$c.mp4" "$OUT/preview_$c.mp4" || echo "the preview of $c failed: see $OUT/logs/preview_$c.log"
}
sheets() {  # experiment gpus: keyframe sheets of renders/ab/<experiment> into OUT
    $PY scripts/abtest.py "experiments/$1.json" --gpus "$2" > "$OUT/logs/$1.log" 2>&1 \
        || echo "$1 failed: see $OUT/logs/$1.log"
    cp "renders/ab/$1"/*.jpg "$OUT/" 2>/dev/null
    cp "renders/ab/$1/summary.txt" "$OUT/$1.txt" 2>/dev/null
}

echo "=== r6 start $(date): backyard r = $BACKYARD_R m, balloon r = $BALLOON_R m, ${free_gb} GB free"
(  # the backyard on GPUs 3-7, alongside the balloons' simulations; the 17 l runs (longest) first
    spread backyard "3 4 5 6 7" B7 B9 B2 B1 B3 B4 B5 B6 B8
    echo "=== backyard simulations done $(date)"
    $PY experiments/r6_metrics.py "$SIMS"/B? > "$OUT/metrics_backyard.txt" 2>&1
    export CUDA_VISIBLE_DEVICES=3,4,5,6,7
    $PY render/whitewater.py "$SIMS/B2" --look experiments/looks/final_backyard.json --out whitewater_x2 \
        --set whitewater.params.k_ta=3200 whitewater.params.k_wc=3200 > "$OUT/logs/whitewater_x2.log" 2>&1
    sheets r6_keys_backyard 5
    for c in B2 B7; do preview "$c" 42:600:2 5; done
    for c in B1 B3 B5; do preview "$c" 390:600:2 5; done
    echo "=== backyard done $(date)"
) &
by=$!
spread balloon "0 1 2" W0 W1 W2
echo "=== balloon simulations done $(date)"
$PY experiments/r6_metrics.py "$SIMS"/W? > "$OUT/metrics_balloon.txt" 2>&1
export CUDA_VISIBLE_DEVICES=0,1,2
sheets r6_keys_balloon 3
preview W0 140:640:2 3
for c in W1 W2; do preview "$c" 352:640:2 3; done
preview B9 390:600:2 3  # (its simulation finished long before)
echo "=== balloon done $(date)"
wait "$by"
export CUDA_VISIBLE_DEVICES=0,1,2,3
sheets r6_spp 4
grep -h "done:" "$OUT"/logs/[BW]?.log > "$OUT/sim_summary.txt" 2>/dev/null
du -sh "$SIMS"/* > "$OUT/sizes.txt" 2>/dev/null
echo "=== r6 done $(date): copy $OUT back"
