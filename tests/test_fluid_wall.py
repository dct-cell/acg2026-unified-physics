"""Walls add the density of the fluid that would fill their side (FluidSolver, fluid_wall_density).

Run:  .venv/bin/python tests/test_fluid_wall.py [arch]

The wall terms (density and gradient of the lattice layers missing behind a wall) must match
explicit lattices of those particles, averaged over lateral offsets, at several distances.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")
import taichi as ti  # noqa: E402

from acgsim.scene import FLUID, PLANE, TUB, Collider, Scene, SimParams  # noqa: E402
from acgsim.world import World  # noqa: E402
from scenes.balloon import TUB_FLOOR, TUB_R0, TUB_R1, TUB_RIM, tub_water  # noqa: E402


def tub_world(r, wall_density):
    prm = SimParams(radius=r, fps=480, substeps=max(2, round(0.02 / r)), iterations=3, fluid_cohesion=0.15,
                    fluid_wall_friction=0.08, settle_time=0.2, settle_damping=25.0, fluid_wall_density=wall_density,
                    domain_min=(-0.5, -0.5, -0.02), domain_max=(0.5, 0.5, 0.6))
    sc = Scene(prm, "tub")
    sc.add_fluid_points(tub_water(2 * r))
    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="deck"))
    sc.add_collider(Collider(TUB, a=(0, 0, TUB_FLOOR), b=(TUB_R0, TUB_R1, TUB_RIM - TUB_FLOOR), name="tub"))
    return World(sc)


def test_integrals():
    """The wall terms against explicit lattices of the particles missing behind a wall (layers at
    z = -r, -3r, ... below the plane), for particles at several heights and lateral offsets."""
    r = 0.003
    w = tub_world(r, True)
    fs = w.fluid
    h, d = fs.h, 2 * r
    heights = np.array([0.6 * r, r, 1.5 * r, 2 * r, 3 * r], np.float32)
    m = len(heights)
    s_f = ti.field(float, shape=m)
    rho_f = ti.field(float, shape=m)
    slope_f = ti.field(float, shape=m)
    s_f.from_numpy(heights)

    @ti.kernel
    def evaluate():
        for k in range(m):
            rho_f[k], slope_f[k] = fs.wall_terms(s_f[k])

    evaluate()
    g = np.arange(-6, 7) * d
    for k, s in enumerate(heights):
        rho_l, grad_l = [], []
        for ox, oy in ((0.0, 0.0), (0.5 * d, 0.0), (0.5 * d, 0.5 * d), (0.3 * d, 0.1 * d)):  # lateral offsets
            zs = -r - np.arange(0, 6) * d
            pts = np.stack(np.meshgrid(g + ox, g + oy, zs, indexing="ij"), -1).reshape(-1, 3)
            rel = np.array([0.0, 0.0, s]) - pts
            dist = np.linalg.norm(rel, axis=1)
            inside = dist < h
            rho_l.append((fs.poly6 * (h * h - dist[inside] ** 2) ** 3).sum() / fs.rho0)
            grad = (fs.spiky * (h - dist[inside]) ** 2 / dist[inside])[:, None] * rel[inside]
            grad_l.append(grad.sum(0)[2] / fs.rho0)
        rho_l, grad_l = np.mean(rho_l), np.mean(grad_l)
        print(f"s = {s / r:.1f} r: density {rho_f[k]:.4f} vs lattice {rho_l:.4f} rho0 | "
              f"gradient {slope_f[k] * r:+.4f} vs {grad_l * r:+.4f} (x r)")
        assert abs(rho_f[k] - rho_l) < 0.01, "wall density differs from the lattice"
        assert abs(slope_f[k] - grad_l) < 0.05 * abs(grad_l) + 0.02 / r, "wall gradient differs from the lattice"
        assert slope_f[k] <= 0.0, "the gradient must point towards the wall"
    print("integrals ok")


if __name__ == "__main__":
    test_integrals()
