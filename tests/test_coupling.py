"""Water-solid coupling conserves momentum, with and without adhesion.

Run:  .venv/bin/python tests/test_coupling.py [arch]

A jittered block of water overlaps a light (300 kg/m^3) and a heavy (5000 kg/m^3) box, so some
particles are compressed and others (at the free surface) in tension. One PBF projection
(FluidSolver.solve_density) must move water and bodies by equal and opposite impulses:
sum_i m_i dp_i = 0, with m_i = 1 / w_i. Adhesion must change how the bodies are pulled.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")
from acgsim.geometry.shapes import box_rigid  # noqa: E402
from acgsim.scene import RIGID, Scene, SimParams  # noqa: E402
from acgsim.world import World  # noqa: E402


def projection(adhesion):
    r = 0.01
    prm = SimParams(radius=r, gravity=(0.0, 0.0, 0.0), fluid_cohesion=0.15, fluid_adhesion=adhesion,
                    domain_min=(-1, -1, -1), domain_max=(1, 1, 1))
    sc = Scene(prm, "coupling")
    sc.add_fluid_box((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2), jitter=0.3, seed=3)
    sc.add_rigid(box_rigid((0.06, 0.06, 0.06), 2 * r, density=300, position=(-0.08, 0.0, 0.15)))
    sc.add_rigid(box_rigid((0.05, 0.05, 0.05), 2 * r, density=5000, position=(0.09, 0.02, -0.05)))
    w = World(sc)
    w._predict(w.dt, 0.0)  # the state at the start of a solver iteration
    w.grid.build(w.p, w.n, w.active)
    w._gather()
    w.fluid.compute_psi()
    p0 = w.p.to_numpy()[: w.n].astype(np.float64)
    w.fluid.solve_density(1.0)
    dp = w.p.to_numpy()[: w.n].astype(np.float64) - p0
    m = 1.0 / w.w.to_numpy()[: w.n]
    impulse = (m[:, None] * dp).sum(0)
    scale = (m * np.linalg.norm(dp, axis=1)).sum()
    return impulse, scale, dp[w.phase.to_numpy()[: w.n] == RIGID]


def main():
    solids = []
    for adhesion in (0.0, 0.15):
        impulse, scale, ds = projection(adhesion)
        rel = np.linalg.norm(impulse) / scale
        print(f"adhesion {adhesion:.2f}: |sum m dp| / sum m |dp| = {rel:.2e}")
        assert rel < 1e-4, "the projection created momentum"
        solids.append(ds)
    change = np.abs(solids[0] - solids[1]).max()
    print(f"largest change of a solid particle's correction with adhesion: {change:.2e} m")
    assert change > 1e-7, "adhesion has no effect"
    print("ok")


if __name__ == "__main__":
    main()
