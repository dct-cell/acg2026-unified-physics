"""Check: the water balloon bursts the way high-speed footage shows it (for a new resolution).

Run:  .venv/bin/python tests/check_burst.py [--radius 0.001]

The balloon scene without the water in the tub, up to 0.4 s. Prints when the dart first cuts the
latex, how the tearing goes on (the crack is a thin line round the balloon; the flapping rubber
keeps tearing into strips afterwards, so the torn share says little), how fast the rubber snaps
back, when the water is free (fewer than a quarter of the latex vertices still within 3r of it) and
how much the ball of water has spread by then (its radius of gyration against the balloon's). Fails
unless the water keeps the balloon's shape until it is free (radius of gyration grown by less than
10 %), the moment the slow motion dwells on, and the latex is off within 60 ms (the crack runs at
~20 m/s by design; at 16x slow motion that is a peel of under a second). A slow crack lets the still
stretched latex squeeze the water out of the opening (see scenes/balloon.py). The time step follows
the radius (substeps = 0.02 / r), and so does the latex's mass per vertex: worth checking before a
final run at a new resolution. At r = 3 mm: free after ~45 ms, the water spread by ~1 %; at
r = 1.5 mm: free after ~35 ms, spread by ~0.4 %.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim import ti_setup  # noqa: E402

ti_setup.init("gpu")
from scipy.spatial import cKDTree  # noqa: E402

from acgsim.scene import FLUID  # noqa: E402
from acgsim.world import World  # noqa: E402
from scenes.balloon import build  # noqa: E402

END = 0.4  # s


def gyration(x):
    return float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))


def main(r):
    scene = build(radius=r, tub_depth=0.0)
    w = World(scene)
    fluid = w.phase.to_numpy()[: w.n] == FLUID
    off = w.cloth_offsets[0]
    n_cloth = len(scene.cloths[0].vertices)
    times, torn, rg, rubber, touching = [], [], [], [], []
    n_tris = len(scene.cloths[0].triangles)
    while w.time < END:
        w.step_frame()
        x = w.x.to_numpy()[: w.n]
        v = w.v.to_numpy()[off:off + n_cloth]
        times.append(w.time)
        torn.append(n_tris - int(w.cloth.alive_triangles().sum()))
        rg.append(gyration(x[fluid]))
        rubber.append(float(np.sqrt((v ** 2).sum(1).mean())))
        near = cKDTree(x[fluid]).query(x[off:off + n_cloth], distance_upper_bound=3.0 * r)[0]
        touching.append(float(np.isfinite(near).mean()))
    times, torn, rg, rubber, touching = map(np.asarray, (times, torn, rg, rubber, touching))
    if not torn[-1]:
        raise SystemExit(f"the balloon never burst (r = {r * 1000:.1f} mm)")
    k0 = int(np.argmax(torn > 0))
    after = lambda dt: int(np.argmin(np.abs(times - times[k0] - dt)))  # noqa: E731
    free = np.flatnonzero((times > times[k0]) & (touching < 0.25))
    print(f"r = {r * 1000:.1f} mm, {w.n} particles, {scene.params.substeps} substeps per frame")
    print(f"first cut at {times[k0]:.3f} s; after " + ", ".join(
        f"{1000 * dt:.0f} ms: torn {100 * torn[after(dt)] / n_tris:.0f} %, touching {100 * touching[after(dt)]:.0f} %"
        for dt in (0.005, 0.01, 0.02, 0.03, 0.05)) + f"; rubber snaps back at up to {rubber.max():.1f} m/s (rms)")
    if not len(free):
        raise SystemExit("the latex never came off the water")
    kf = free[0]
    spread = rg[kf] / rg[k0]
    print(f"the water is free {1000 * (times[kf] - times[k0]):.1f} ms after the cut; radius of gyration "
          f"{rg[k0] * 1000:.1f} mm at the cut, {rg[kf] * 1000:.1f} mm then ({100 * (spread - 1):+.1f} %), "
          f"{rg[-1] * 1000:.1f} mm at {END} s")
    assert times[kf] - times[k0] < 0.06, "the latex comes off too slowly: it squeezes the water out of the opening"
    assert spread < 1.10, "the water did not keep the balloon's shape while the latex peeled off"
    print("ok")


if __name__ == "__main__":
    main(float(sys.argv[sys.argv.index("--radius") + 1]) if "--radius" in sys.argv else 0.0015)
