"""A moving nozzle (Emitter.motion): it pours what Emitter.count says, and the water leaves it with
the nozzle's own velocity added.

Run:  .venv/bin/python tests/test_emitter.py [arch]

The nozzle slides along +x at U while it pours straight down at S, with gravity off: right after a
layer leaves, its velocity must be (U, 0, -S). The amount poured over a flow that ramps up and down
must match Emitter.count (which sizes the particle buffers).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")
from acgsim.scene import Emitter, Scene, SimParams  # noqa: E402
from acgsim.world import World  # noqa: E402

U, S = 0.4, 1.5  # m/s


def nozzle(t):
    ramp = np.clip(t / 0.05, 0.0, 1.0) * np.clip((0.3 - t) / 0.05, 0.0, 1.0)  # flow up and down
    return (U * t, 0.0, 0.5), (0.0, 0.0, -1.0), S * ramp


def main():
    r = 0.004
    prm = SimParams(radius=r, fps=200, substeps=4, gravity=(0.0, 0.0, 0.0), fluid_cohesion=0.0,
                    domain_min=(-1, -1, -1), domain_max=(1, 1, 1))
    sc = Scene(prm, "emitter")
    em = Emitter(radius=0.012, motion=nozzle, start=0.0, stop=0.3)
    expected = em.count(2 * r)
    sc.add_emitter(em, capacity=expected + 100)
    w = World(sc)
    first = []
    while w.time < 0.32:
        n0 = w.n
        w.step_frame()
        if 0.1 < w.time < 0.2 and w.n > n0:  # full flow: the newest layers, before they meet older water
            v = w.v.to_numpy()[n0:w.n].astype(np.float64)
            first.append(v.mean(0))
    poured = w.n
    vel = np.mean(first, axis=0)
    print(f"poured {poured} particles (Emitter.count {expected}); fresh water moves at {np.round(vel, 3)} "
          f"(nozzle {U}, 0, {-S})")
    assert abs(poured - expected) <= 0.02 * expected + len(em.disc(2 * r)), (poured, expected)
    assert np.allclose(vel, (U, 0.0, -S), atol=0.03), vel
    print("emitter ok")


if __name__ == "__main__":
    main()
