#!/usr/bin/env bash
# The final renders from two round-6 candidates (experiments/r6.sh), once their parameters are the
# scenes' defaults (committed and pulled). It first checks that the scenes as committed are exactly
# what simulated the two candidates (scene.json keeps their build arguments and SimParams), then moves
# the earlier final simulations and renders aside (kept, with the date), moves the candidates into
# place as out/backyard_final and out/balloon_final and runs final.sh. From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" SAMPLES=256 nohup bash experiments/r6_final.sh B2 W0 > renders/r6_final.log 2>&1 &
#
# Interrupted during the renders? Run final.sh, not this again.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
[ $# -eq 2 ] || { echo "usage: $0 <backyard candidate, e.g. B2> <balloon candidate, e.g. W0>"; exit 1; }
for c in "$1" "$2"; do [ -d "out/r6/$c" ] || { echo "no out/r6/$c"; exit 1; }; done
source experiments/final_sims.sh
$PY scripts/sim.py "${BACKYARD_SIM[@]}" --frames 0 --out "out/r6/$1"  # refuses unless the defaults made $1
$PY scripts/sim.py "${BALLOON_SIM[@]}" --frames 0 --out "out/r6/$2"
stamp=$(date +%Y%m%d-%H%M)
mkdir -p out/old
for s in backyard balloon; do
    if [ -d "out/${s}_final" ]; then mv "out/${s}_final" "out/old/${s}_final_$stamp"; fi
done
if [ -d renders/final ]; then mv renders/final "renders/final_$stamp"; fi
mv "out/r6/$1" out/backyard_final
mv "out/r6/$2" out/balloon_final
bash experiments/final.sh
