"""The fused cloth kernel (all sweeps and colours unrolled into one launch) must equal one launch per colour.

Run:  .venv/bin/python tests/test_cloth.py [--arch cpu]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[sys.argv.index("--arch") + 1] if "--arch" in sys.argv else "gpu")
import taichi as ti  # noqa: E402

from acgsim.geometry.shapes import grid_cloth  # noqa: E402
from acgsim.scene import Cloth, Scene, SimParams  # noqa: E402
from acgsim.world import World  # noqa: E402


def main():
    r = 0.01
    sc = Scene(SimParams(radius=r, cloth_iterations=2, domain_min=(-1, -1, -1), domain_max=(1, 1, 1)))
    v, t, corners = grid_cloth(0.6, 0.6, 30, 30, (-0.3, -0.3, 0.5), (1, 0, 0), (0, 1, 0))
    sc.add_cloth(Cloth(v, t, stretch_compliance=1e-4, pinned=corners, long_range=False))
    w = World(sc)
    cs = w.cloth
    rng = np.random.default_rng(0)
    p0 = w.p.to_numpy()
    p0[: len(v)] += rng.normal(0, 0.01, (len(v), 3)).astype(np.float32)  # perturb: constraints violated
    inv_dt2 = 1.0 / w.dt ** 2

    @ti.kernel
    def one_colour(begin: ti.i32, end: ti.i32, inv_dt2: ti.f32):
        for c in range(begin, end):
            cs._project(c, inv_dt2)

    w.p.from_numpy(p0)
    cs.begin_substep()
    cs._solve(inv_dt2)
    fused = w.p.to_numpy()

    w.p.from_numpy(p0)
    cs.begin_substep()
    for _ in range(2):  # cloth_iterations sweeps
        for begin, end in cs.color_ranges:
            one_colour(begin, end, inv_dt2)
    reference = w.p.to_numpy()

    err = float(np.abs(fused - reference).max())
    moved = float(np.abs(fused - p0).max())
    print(f"{cs.n_colors} colours, {cs.n_constraints} constraints: max |fused - per-colour| = {err:.2e} "
          f"(positions moved up to {moved:.2e})")
    assert moved > 1e-4 and err < 1e-6
    print("ok")


if __name__ == "__main__":
    main()
