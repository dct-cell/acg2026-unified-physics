# The final simulations' options, sourced by r2.sh (which runs them), r3.sh and r5.sh (which run the
# backyard and the balloon again) and by r4.sh and final.sh (which refresh their render settings, e.g.
# shots framed after the previews, with scripts/sim.py --frames 0: that refuses unless the options are
# the ones the frames were simulated with).
BALLOON_R=${BALLOON_R:-0.001}
BACKYARD_R=${BACKYARD_R:-0.0015}
BALLOON_SIM=(scenes/balloon.py --set "radius=$BALLOON_R" --precision f64)
BACKYARD_SIM=(scenes/backyard.py --set "radius=$BACKYARD_R" --precision f64)

refresh_render_settings() {  # the scenes' current render settings and shots, into the final simulations
    $PY scripts/sim.py "${BALLOON_SIM[@]}" --frames 0 --out out/balloon_final
    $PY scripts/sim.py "${BACKYARD_SIM[@]}" --frames 0 --out out/backyard_final
}
