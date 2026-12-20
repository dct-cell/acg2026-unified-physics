#!/usr/bin/env bash
# Three scenes without water, one per pair of materials the film does not show on its own:
#   knockdown   rigid <-> rigid   a ball knocks down a pyramid of blocks
#   drape       rigid <-> cloth   a cloth is laid over a still life, then pulled away
#   sheets      cloth <-> cloth   two sheets fall onto a hammock
# Each is run in three versions (the table below), so the best can be picked afterwards. The
# simulations run side by side, one per GPU; every version is then rendered on all GPUs.
#
#   bash experiments/oral_pairs.sh              print the commands, run nothing
#   GPUS=8 bash experiments/oral_pairs.sh --run
#
# Environment: GPUS (1), SIMS_PER_GPU (1; with 2, the nine simulations fit on eight GPUs at once),
# SAMPLES (256), ONLY (a regular expression: only the versions whose name matches, e.g. ONLY='sheets'
# or ONLY='_a$'), TAG (suffix of the working and output directories, for a second round next to the
# first). For a small test on another machine: ARCH (cuda), PRECISION (f64), DEVICE (CUDA), RES
# ("1920 1080"), RADIUS (overrides the particle radius of every version).
# A simulation that ran to its end leaves <work>/<name>.sim.done and is not run again; one that was
# interrupted is. Finished frames of a render are reused. So an interrupted run can be started again.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:---dry-run}
usage='Usage: bash experiments/oral_pairs.sh [--dry-run | --run]'
if (( $# > 1 )); then echo "$usage" >&2; exit 2; fi
case "$mode" in
    --dry-run|--run) ;;
    -h|--help) echo "$usage"; exit 0 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac

py=.venv/bin/python
gpus=${GPUS:-1}
per_gpu=${SIMS_PER_GPU:-1}
samples=${SAMPLES:-256}
arch=${ARCH:-cuda}
precision=${PRECISION:-f64}
device=${DEVICE:-CUDA}
read -r -a res <<< "${RES:-1920 1080}"
tag=${TAG:-}
work=out/oral-pairs$tag
clips=$work/clips
dest=renders/oral_pairs$tag
look=experiments/looks/pairs.json
[[ "$gpus" =~ ^[1-9][0-9]*$ ]] || { echo "GPUS must be a positive integer" >&2; exit 2; }
[[ "$per_gpu" =~ ^[1-9][0-9]*$ ]] || { echo "SIMS_PER_GPU must be a positive integer" >&2; exit 2; }

# name | scene | simulated frames | build arguments (scripts/sim.py --set)
versions=(
    "knockdown_a|knockdown|600|radius=0.0015"
    "knockdown_b|knockdown|600|radius=0.0015 speed=6 aim=0.06"
    "knockdown_c|knockdown|600|radius=0.0015 layers=4 speed=6 ball_density=2500 aim=0.1"
    "drape_a|drape|372|radius=0.0015"
    "drape_b|drape|372|radius=0.0015 cloth_density=0.3 friction=0.6 pull=1.5"
    "drape_c|drape|372|radius=0.001 slack=0.68"
    "sheets_a|sheets|570|radius=0.0015"
    "sheets_b|sheets|570|radius=0.0015 sag=0.95 friction=0.25"
    "sheets_c|sheets|570|radius=0.001"
)

# The GPUs to use: the first $gpus of CUDA_VISIBLE_DEVICES if it lists that many, else 0 .. gpus-1.
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-}"
if (( ${#devices[@]} < gpus )); then
    devices=()
    for (( g = 0; g < gpus; g++ )); do devices+=("$g"); done
fi

run() {
    if [[ "$mode" == --dry-run ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [[ "$mode" == --run ]]; then
    [[ -x "$py" ]] || { echo "Set up .venv first (see README.md)" >&2; exit 1; }
    [[ -x "${BLENDER:-}" && -f "${BLENDER:-}" ]] || { echo "Set BLENDER to the Blender executable" >&2; exit 1; }
    # The renders come hours after the start: find out now if Blender cannot start here.
    "$BLENDER" --version > /dev/null 2>&1 || { echo "Blender does not start: try \"\$BLENDER\" --version" >&2; exit 1; }
fi
run "$py" scripts/fetch_assets.py --check
run mkdir -p "$clips" "$dest"

selected=()
for v in "${versions[@]}"; do
    name=${v%%|*}
    if [[ -z "${ONLY:-}" || "$name" =~ $ONLY ]]; then selected+=("$v"); fi
done
(( ${#selected[@]} )) || { echo "ONLY='${ONLY:-}' matches no version" >&2; exit 2; }

# Stage 1: the simulations, in waves of SIMS_PER_GPU per GPU. Only the frames of the shots are written.
simulate() {
    local gpu=$1 name=$2 scene=$3 frames=$4 args=$5
    local -a build
    read -r -a build <<< "$args"
    if [[ -n "${RADIUS:-}" ]]; then build=("${build[@]/#radius=*/radius=$RADIUS}"); fi
    if [[ "$mode" == --run && -e "$work/$name.sim.done" ]]; then
        echo "[oral_pairs] $name: simulated before ($work/$name.sim.done), not again"
        return 0
    fi
    run env "CUDA_VISIBLE_DEVICES=$gpu" PYTHONUNBUFFERED=1 "$py" scripts/sim.py "scenes/$scene.py" --arch "$arch" --precision "$precision" \
        --frames "$frames" --out "$work/$name" --export shots --set "${build[@]}" || return 1
    if [[ "$mode" == --run ]]; then : > "$work/$name.sim.done"; fi
}
k=0
pids=()
failed=0
for v in "${selected[@]}"; do
    IFS='|' read -r name scene frames args <<< "$v"
    if [[ "$mode" == --dry-run ]]; then
        simulate "${devices[k % gpus]}" "$name" "$scene" "$frames" "$args"
    else
        simulate "${devices[k % gpus]}" "$name" "$scene" "$frames" "$args" > "$work/$name.sim.log" 2>&1 &
        pids+=("$!")
        echo "[oral_pairs] $name: simulating on GPU ${devices[k % gpus]} (log $work/$name.sim.log)"
    fi
    k=$((k + 1))
    if (( k % (gpus * per_gpu) == 0 || k == ${#selected[@]} )) && [[ "$mode" == --run ]]; then
        for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
        pids=()
    fi
done
if (( failed )); then echo "[oral_pairs] a simulation failed: see $work/*.sim.log" >&2; exit 1; fi

# Stage 2: every version rendered on all GPUs (its shots, joined), and copied to the output directory.
for v in "${selected[@]}"; do
    IFS='|' read -r name scene frames args <<< "$v"
    run "$py" scripts/make_video.py "$work/$name" --shots --look "$look" --samples "$samples" \
        --res "${res[@]}" --fps 30 --gpus "$gpus" --device "$device" --out "$clips/$name"
    run cp "$clips/$name.mp4" "$dest/$name.mp4"
done
if [[ "$mode" == --run ]]; then
    echo "=== oral_pairs done: $(ls "$dest"/*.mp4 | wc -l) clips in $dest"
fi
