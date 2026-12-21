#!/usr/bin/env bash
# The talk's clip of water alone, and the particle view of the film's backyard shot.
#
# Water: scenes/wave.py, the benchmark's dam break (scenes/dam_break.py) without obstacles, in a glass
# tank in a dark studio, lit from behind, at quarter speed. Eight versions, to pick from: a thin sheet of water turns
# into a lace of threads in a particle surface, and how much water ends up in such sheets depends on
# the column (how hard the wave hits the far wall), the particle size, the water's cohesion and
# viscosity, and on what the surface leaves out as drops. Versions a to h vary one at a time around
# the benchmark's own column, at the usual time step. In all of them the water climbs the far wall
# to about three times the column's height: the fluid gives under the impact (scenes/wave.py).
# Versions i to p repeat it with smaller time steps (ONLY='wave_[i-p]'), in the order of the time
# their simulations take. What counts is substeps x iterations per layer of particles in the column:
# measured on coarser runs, 0.25 to 0.3 gives a climb of 2 to 3 column heights, 0.5 gives 2, 0.65 gives
# 1.35 and 1 gives 1; the versions span 0.5 to 1.
# The simulations start side by side, one per GPU. A version is rendered on all GPUs as soon as its
# simulation and those before it in the table are done, while the later ones still run;
# experiments/wave_check.py first prints when its front reached the far wall and how high it climbed.
#
# Backyard: the particle view (experiments/looks/particles.json) of the shots of the film's backyard
# clip, from the simulation that clip was rendered from, for a split screen of particles and render.
# The simulation is BACKYARD_SIM, or else the one named by the newest out/*/clips/backyard.edit.json;
# without one this part is left out. In ONLY its name is backyard_particles.
#
#   bash experiments/oral_water.sh              print the commands, run nothing
#   GPUS=8 bash experiments/oral_water.sh --run
#
# Environment: GPUS (1), SIMS_PER_GPU (1), SAMPLES (256), ONLY (a regular expression: only the
# versions whose name matches, e.g. ONLY='wave_[ab]'), TAG (suffix of the working and output
# directories), BACKYARD_SIM. For a small test on another machine: ARCH (cuda), PRECISION (f64),
# DEVICE (CUDA), RES ("1920 1080"), RADIUS (overrides the particle radius of every version).
# A simulation that ran to its end leaves <work>/<name>.sim.done and is not run again; one that was
# interrupted is. Finished frames of a render are reused. So an interrupted run can be started again.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:---dry-run}
usage='Usage: bash experiments/oral_water.sh [--dry-run | --run]'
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
work=out/oral-water$tag
clips=$work/clips
dest=renders/oral_water$tag
[[ "$gpus" =~ ^[1-9][0-9]*$ ]] || { echo "GPUS must be a positive integer" >&2; exit 2; }
[[ "$per_gpu" =~ ^[1-9][0-9]*$ ]] || { echo "SIMS_PER_GPU must be a positive integer" >&2; exit 2; }

# name | scene | simulated frames | build arguments (scripts/sim.py --set)
versions=(
    "wave_a|wave|408|radius=0.002 height=0.6 length=0.4 steps=1"                  # the benchmark's column
    "wave_b|wave|408|radius=0.0015 height=0.6 length=0.4 steps=1"                 # the same, finer
    "wave_c|wave|408|radius=0.0015 height=0.5 length=0.3 steps=1"                 # the film's column: less water
    "wave_d|wave|408|radius=0.0015 height=0.4 length=0.45 steps=1"                # lower and longer: a gentler, thicker wave
    "wave_e|wave|408|radius=0.002 height=0.7 length=0.3 steps=1"                  # taller and shorter: the hardest hit
    "wave_f|wave|408|radius=0.002 height=0.6 length=0.4 steps=1 cohesion=0.05"    # half the cohesion: breaks up sooner
    "wave_g|wave|408|radius=0.002 height=0.6 length=0.4 steps=1 xsph=3.0"         # half the viscosity: a livelier surface
    "wave_h|wave|408|radius=0.002 height=0.6 length=0.4 steps=1 droplets=12"      # more of the thin water drawn as drops
    "wave_i|wave|408|radius=0.0025 height=0.6 length=0.4 steps=2"                 # 2.5 mm, twice the substeps: the quickest
    "wave_j|wave|408|radius=0.0025 height=0.6 length=0.4 steps=3"                 # 2.5 mm, three times
    "wave_k|wave|408|radius=0.002 height=0.6 length=0.4 steps=2"                  # twice the substeps
    "wave_l|wave|408|radius=0.002 height=0.6 length=0.4 steps=2.5"                # two and a half times
    "wave_m|wave|408|radius=0.002 height=0.7 length=0.3 steps=3"                  # three times, the taller column
    "wave_n|wave|408|radius=0.002 height=0.6 length=0.4 steps=3"                  # three times: the likeliest pick
    "wave_o|wave|408|radius=0.002 height=0.6 length=0.4 steps=2 iterations=5"     # twice, and 5 iterations
    "wave_p|wave|408|radius=0.002 height=0.6 length=0.4 steps=4"                  # four times: towards a damped wave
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
backyard=0
if [[ -z "${ONLY:-}" || backyard_particles =~ $ONLY ]]; then backyard=1; fi
(( ${#selected[@]} + backyard )) || { echo "ONLY='${ONLY:-}' matches no version" >&2; exit 2; }

# Stage 1: the simulations, in waves of SIMS_PER_GPU per GPU. Only the frames of the shots are written.
simulate() {
    local gpu=$1 name=$2 scene=$3 frames=$4 args=$5
    local -a build
    read -r -a build <<< "$args"
    if [[ -n "${RADIUS:-}" ]]; then build=("${build[@]/#radius=*/radius=$RADIUS}"); fi
    if [[ "$mode" == --run && -e "$work/$name.sim.done" ]]; then
        echo "[oral_water] $name: simulated before ($work/$name.sim.done), not again"
        return 0
    fi
    run env "CUDA_VISIBLE_DEVICES=$gpu" PYTHONUNBUFFERED=1 "$py" scripts/sim.py "scenes/$scene.py" --arch "$arch" --precision "$precision" \
        --frames "$frames" --out "$work/$name" --export shots --set "${build[@]}" || return 1
    if [[ "$mode" == --run ]]; then : > "$work/$name.sim.done"; fi
}
k=0
pids=()       # of the last wave, in the order of the table
first=0       # index of that wave's first version
failed=0
for v in ${selected[@]+"${selected[@]}"}; do
    IFS='|' read -r name scene frames args <<< "$v"
    if [[ "$mode" == --dry-run ]]; then
        simulate "${devices[k % gpus]}" "$name" "$scene" "$frames" "$args"
    else
        simulate "${devices[k % gpus]}" "$name" "$scene" "$frames" "$args" > "$work/$name.sim.log" 2>&1 &
        pids+=("$!")
        echo "[oral_water] $name: simulating on GPU ${devices[k % gpus]} (log $work/$name.sim.log)"
    fi
    k=$((k + 1))
    # a full wave that is not the last one is waited for here; the last one while the renders go on
    if (( k % (gpus * per_gpu) == 0 && k < ${#selected[@]} )) && [[ "$mode" == --run ]]; then
        for pid in "${pids[@]}"; do wait "$pid" || true; done
        pids=()
        first=$k
    fi
done

# Stage 2: every version rendered on all GPUs once its simulation is done, and copied to the output
# directory. A version whose simulation failed is left out; the others are still rendered.
k=0
for v in ${selected[@]+"${selected[@]}"}; do
    IFS='|' read -r name scene frames args <<< "$v"
    if [[ "$mode" == --run ]]; then
        if (( k >= first )); then wait "${pids[k - first]}" || true; fi
        if [[ ! -e "$work/$name.sim.done" ]]; then
            echo "[oral_water] $name: the simulation failed (see $work/$name.sim.log), not rendered" >&2
            failed=1
            k=$((k + 1))
            continue
        fi
    fi
    k=$((k + 1))
    run "$py" experiments/wave_check.py "$work/$name"
    run "$py" scripts/make_video.py "$work/$name" --shots --samples "$samples" \
        --res "${res[@]}" --fps 30 --gpus "$gpus" --device "$device" --out "$clips/$name"
    run cp "$clips/$name.mp4" "$dest/$name.mp4"
done

# Stage 3: the backyard's particle view, in the shots of its clip.
if (( backyard )); then
    sim=${BACKYARD_SIM:-}
    if [[ -z "$sim" && -x "$py" ]]; then
        edit=$(ls -t out/*/clips/backyard.edit.json 2> /dev/null | head -n 1 || true)
        if [[ -n "$edit" ]]; then
            sim=$("$py" -c 'import json, sys; print(json.load(open(sys.argv[1]))["sim"])' "$edit")
            echo "[oral_water] backyard: the simulation of $edit"
        fi
    fi
    if [[ -n "$sim" && -e "$sim/scene.json" ]]; then
        run "$py" scripts/make_video.py "$sim" --shots --look experiments/looks/particles.json --samples 128 \
            --res "${res[@]}" --fps 30 --gpus "$gpus" --device "$device" --out "$clips/backyard_particles"
        run cp "$clips/backyard_particles.mp4" "$dest/backyard_particles.mp4"
    else
        echo "[oral_water] backyard: no simulation at '${sim:-}' (set BACKYARD_SIM): the particle view is left out"
    fi
fi
if [[ "$mode" == --run ]]; then
    echo "=== oral_water done: $(ls "$dest"/*.mp4 | wc -l) clips in $dest"
    if (( failed )); then echo "[oral_water] but a simulation failed: see above" >&2; exit 1; fi
fi
