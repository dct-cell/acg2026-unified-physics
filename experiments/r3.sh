#!/usr/bin/env bash
# Round 3 on the 8xA100 server (after r2): the backyard simulated again (its water now wets the deck),
# the balloon's whitewater made again (the final looks' emission rates), then the final renders
# (final.sh). From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" bash experiments/r3.sh
#
# Interrupted during the renders? Run final.sh, not this again (this deletes and simulates anew).
# Results: renders/final/{balloon,backyard,film}.mp4, the new backyard's storyboard and the logs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
source experiments/final_sims.sh
mkdir -p renders/final
rm -rf out/backyard_final out/balloon_final/whitewater  # the old deck's water, the old whitewater rates
$PY scripts/sim.py "${BACKYARD_SIM[@]}" --frames 600 --export shots --out out/backyard_final 2>&1 \
    | tee renders/final/sim_backyard.log
$PY render/storyboard.py out/backyard_final --out renders/final/storyboard_backyard.png --per-shot 5
bash experiments/final.sh
