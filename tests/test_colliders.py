"""Signed distances of the analytic colliders at known points (tub: inside, wall, outside, rim).

Run:  .venv/bin/python tests/test_colliders.py [arch]
"""

import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")
from acgsim.physics.colliders import Colliders  # noqa: E402
from acgsim.scene import TUB, Collider  # noqa: E402


class _World:  # the colliders only need the radius and the fluid friction at construction
    class params:
        fluid_wall_friction = 0.0


def main():
    r0, r1, height, t = 0.2, 0.3, 0.4, 0.03  # inner radius at floor / rim, rim height, wall thickness
    slope = (r1 - r0) / height
    cs = 1.0 / np.sqrt(1.0 + slope ** 2)
    col = Colliders(_World(), [Collider(TUB, a=(1.0, 2.0, 0.5), b=(r0, r1, height), thickness=t)])
    cases = [  # (point relative to the floor centre, expected distance, expected normal)
        ((0.0, 0.0, 0.05), 0.05, (0, 0, 1)),                                   # above the floor
        ((r0 + slope * 0.2 - 0.04, 0.0, 0.2), 0.04 * cs, (-cs, 0, slope * cs)),  # inside, near the wall
        ((0.0, -(r0 + slope * 0.2 + t + 0.05), 0.2), 0.05 * cs, (0, -cs, -slope * cs)),  # outside the wall
        ((r1 + t / 2, 0.0, height + 0.02), 0.02, (0, 0, 1)),                   # on top of the rim
        ((0.0, 0.0, -0.01), -0.01, (0, 0, 1)),                                 # sunk into the floor
        ((0.0, -(r0 + t + 0.02), -0.02), 0.02, (0, -1, 0)),                    # beside its base: no gap under it
        ((0.1, 0.0, -0.05), -0.05, (0, 0, 1)),                                 # under the tub = inside the solid
    ]
    m = len(cases)
    pts = ti.Vector.field(3, ti.f32, shape=m)
    dist = ti.field(ti.f32, shape=m)
    nrm = ti.Vector.field(3, ti.f32, shape=m)
    pts.from_numpy(np.array([c[0] for c in cases], np.float32) + np.array([1.0, 2.0, 0.5], np.float32))

    @ti.kernel
    def evaluate():
        for k in range(m):
            d, n = col.sdf(0, pts[k])
            dist[k] = d
            nrm[k] = n

    evaluate()
    for k, (_, d_ref, n_ref) in enumerate(cases):
        assert abs(dist[k] - d_ref) < 1e-5, (k, dist[k], d_ref)
        assert np.allclose(nrm[k].to_numpy(), n_ref, atol=1e-5), (k, nrm[k], n_ref)
    print("tub ok")


if __name__ == "__main__":
    main()
