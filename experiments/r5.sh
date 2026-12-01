#!/usr/bin/env bash
# Round 5 on the 8xA100 server (after r3): the balloon simulated again (it lands in the middle of the
# tub, in 20 cm of water), then the final renders of both scenes with the water surfaces made again
# (only still water is smoothed) and the latex at its full thickness. From the repository root:
#
#   export BLENDER=/path/to/blender-4.2/blender
#   AUTHOR="Your Name" bash experiments/r5.sh
#
# The previous results move to renders/final_r3. Interrupted during the renders? Run final.sh, not
# this again (this deletes the balloon and simulates it anew).
# Results: renders/final/{balloon,backyard,film}.mp4, the balloon's storyboard and the logs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/fetch_assets.py --check || exit 1
[ -x "${BLENDER:-}" ] || { echo "export BLENDER=/path/to/blender-4.2/blender first"; exit 1; }
source experiments/final_sims.sh
if [ -d renders/final ]; then rm -rf renders/final_r3 && mv renders/final renders/final_r3; fi  # kept
rm -rf out/balloon_final out/backyard_final/{mesh_final,whitewater,audio}  # the balloon moves; new surfaces
mkdir -p renders/final
$PY scripts/sim.py "${BALLOON_SIM[@]}" --frames 640 --export shots --out out/balloon_final 2>&1 \
    | tee renders/final/sim_balloon.log
$PY render/storyboard.py out/balloon_final --out renders/final/storyboard_balloon.png --per-shot 5
bash experiments/final.sh
