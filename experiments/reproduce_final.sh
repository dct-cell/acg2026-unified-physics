#!/usr/bin/env bash
# Rebuild the four final scenes, six standalone clips and their compilation.
# The default is a read-only command preview. Only --run starts GPU work.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:---dry-run}
usage='Usage: bash experiments/reproduce_final.sh [--dry-run | --run]'
if (( $# > 1 )); then echo "$usage" >&2; exit 2; fi
case "$mode" in
    --dry-run|--run) ;;
    -h|--help) echo "$usage"; exit 0 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac

py=.venv/bin/python
gpus=${GPUS:-1}
author=${AUTHOR:-Yanmohan Wang}
work=out/final-demo
clips=$work/clips
dest=renders/reproduced
looks=experiments/looks
[[ "$gpus" =~ ^[1-9][0-9]*$ ]] || { echo "GPUS must be a positive integer" >&2; exit 2; }

run() {
    if [[ "$mode" == --dry-run ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if [[ "$mode" == --run ]]; then
    for path in "$work" "$dest"; do
        if [[ -e "$path" || -L "$path" ]]; then
            echo "Refusing to overwrite $path. Move it aside before a new run." >&2
            exit 1
        fi
    done
    [[ -x "$py" ]] || { echo "Set up .venv first (see README.md)" >&2; exit 1; }
    [[ -x "${BLENDER:-}" && -f "${BLENDER:-}" ]] || { echo "Set BLENDER to the Blender executable" >&2; exit 1; }
fi
run "$py" scripts/fetch_assets.py --check
run mkdir -p out renders
run mkdir "$work" "$clips"

# R7 exported every frame for wet maps and the final buoyancy measurement.
# R9 and R10 exported the union of the frames used in their shots.
simulate() {
    local name=$1 frames=$2 radius=$3
    shift 3
    run "$py" scripts/sim.py "scenes/$name.py" --arch cuda --precision f64 \
        --frames "$frames" --out "$work/$name" --set "radius=$radius" "$@"
}
simulate backyard      600 0.001
simulate buoyancy      480 0.0025
run "$py" experiments/buoyancy_check.py "$work/buoyancy" --frame 479
simulate balloon      1800 0.001 --export shots
simulate dam_obstacles 720 0.002 fps=240 --export shots

# A shot's output prefix also names its edit metadata and PNG directory.
video() {
    local scene=$1 clip=$2 look=$3 samples=$4
    shift 4
    run "$py" scripts/make_video.py "$work/$scene" --shots "$@" --look "$looks/$look.json" \
        --samples "$samples" --res 1920 1080 --fps 30 --gpus "$gpus" --device CUDA --out "$clips/$clip"
}
video backyard      backyard             final_backyard 256
video buoyancy      buoyancy             final_studio   256
video balloon       balloon              final_balloon  256
video balloon       balloon_particles    particles      128 impact jet
video dam_obstacles dam_obstacles        final_studio   256 collapse slosh
video dam_obstacles dam_replay           final_studio   256 replay
video dam_obstacles dam_replay_particles particles      128 replay

# Only the compilation trims the balloon. Its standalone MP4 keeps the ending.
run "$py" scripts/compile_film.py \
    --balloon "$clips/balloon" --backyard "$clips/backyard" \
    --particles "$clips/balloon_particles" --split balloon:jet \
    --clip "dam_obstacles=$clips/dam_obstacles" --clip "dam_replay=$clips/dam_replay" \
    --extra-split "dam_replay:replay=$clips/dam_replay_particles" \
    --clip "buoyancy=$clips/buoyancy" --shorten balloon=5 \
    --author "$author" --out "$clips/film.mp4"

# Keep the intermediate dam particle view in the working directory.
run mkdir "$dest"
run cp "$clips"/{film,balloon,balloon_particles,backyard,buoyancy,dam_obstacles,dam_replay}.mp4 "$dest/"
