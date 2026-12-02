#!/usr/bin/env bash
# Round 5 on the 8xA100 server (after r3): both scenes simulated with the continuous single-view
# shots (backyard ~4 min, balloon ~78 min, centred in 20 cm of water), then final.sh with crisp
# water surfaces (only still water smoothed, diffuse light through water, no motion blur).
# From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" bash experiments/r5.sh
#
# The previous results move to renders/final_r3. Interrupted during the renders? Run final.sh, not
# this again (this deletes and simulates anew).
# Results: renders/final/{balloon,backyard,film}.mp4, both storyboards and the logs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
source experiments/final_sims.sh
if [ -d renders/final ]; then rm -rf renders/final_r3 && mv renders/final renders/final_r3; fi  # kept
rm -rf out/backyard_final out/balloon_final  # new continuous shots + centred balloon in 20 cm water
mkdir -p renders/final
$PY scripts/sim.py "${BACKYARD_SIM[@]}" --frames 600 --export shots --out out/backyard_final 2>&1 \
    | tee renders/final/sim_backyard.log
$PY render/storyboard.py out/backyard_final --out renders/final/storyboard_backyard.png --per-shot 5
$PY scripts/sim.py "${BALLOON_SIM[@]}" --frames 640 --export shots --out out/balloon_final 2>&1 \
    | tee renders/final/sim_balloon.log
$PY render/storyboard.py out/balloon_final --out renders/final/storyboard_balloon.png --per-shot 5
bash experiments/final.sh
