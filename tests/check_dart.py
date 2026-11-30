"""Check: the balloon scene's dart thrown through a free ball of water (zero gravity, no latex).

Run:  .venv/bin/python tests/check_dart.py [--radius 0.002] [--adhesion 0.0]

A real ~20 g dart crossing 15 cm of water at 6 m/s loses roughly 0.5-1 m/s (drag mostly on its
barrel) and flies on. Prints the entry and exit speeds, the momentum the ball received, how much
water rides along with the dart afterwards and how far trailing water reaches. Fails if the dart
keeps less than 75 % of its speed (the old particle dart, with 2r-thick flights and most of its
mass in them, stopped inside the ball and stuck to its far side). Meant for the resolutions of the
films (r <= 2 mm): water keeps 2r from the dart's particles, so to the water the dart is about
(barrel ring + 2r) thick, 6 mm at r = 2 mm (81 % kept) but 9 mm at r = 3 mm (57 % kept), against a
3.6 mm barrel.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim import ti_setup  # noqa: E402

ti_setup.init("gpu")
from acgsim.scene import FLUID, Scene, SimParams  # noqa: E402
from acgsim.world import World  # noqa: E402
from scenes.balloon import DART_AXIS, dart  # noqa: E402

BALL = 0.075
SPEED = 6.0


def main(r: float, adhesion: float):
    d = 2.0 * r
    prm = SimParams(radius=r, fps=480, substeps=max(2, round(0.02 / r)), iterations=3, gravity=(0.0, 0.0, 0.0),
                    domain_min=(-1, -1, -1), domain_max=(1, 1, 1), fluid_cohesion=0.15, fluid_wall_friction=0.08,
                    fluid_adhesion=adhesion)
    sc = Scene(prm, "dart_check")
    k = int(np.ceil(BALL / d))
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3) * d
    sc.add_fluid_points(g[(g ** 2).sum(1) < BALL * BALL])
    sc.add_rigid(dart(r, (0.25, 0.0, 0.0), velocity=(-SPEED, 0.0, 0.0), release_time=1e-6))
    w = World(sc)
    tail = -(w.scene.rigids[0].local_points[:, 0].min())  # centre of mass to the back of the dart
    m_dart = (2 * r) ** 3 * w.scene.rigids[0].densities().sum()
    m_fluid = 1000.0 * d ** 3

    com_prev = w.rigid.transforms()[0][0].copy()
    speeds, exit_speed, frame = [], None, 0
    while frame < 400:
        w.step_frame()
        frame += 1
        com = w.rigid.transforms()[0][0].copy()
        speeds.append(np.linalg.norm(com - com_prev) * prm.fps)
        com_prev = com
        if com[0] < -BALL - tail - 2 * d:  # the whole dart is out of the ball
            if exit_speed is None:
                exit_frame = frame
            exit_speed = np.mean(speeds[-3:])
            if frame >= exit_frame + 20:  # let the water it dragged out separate or not
                break
    if exit_speed is None:
        print(f"dart stuck: speed {speeds[-1]:.2f} m/s after {frame} frames, centre at x = {com[0]:.3f} m")
        raise SystemExit(1)

    ph = w.phase.to_numpy()[: w.n]
    x = w.x.to_numpy()[: w.n][ph == FLUID]
    v = w.v.to_numpy()[: w.n][ph == FLUID]
    centre = x.mean(0)
    dist = np.linalg.norm(x - centre, axis=1)
    out = dist > BALL + 3 * d
    near_dart = np.linalg.norm(x - com, axis=1) < 0.03
    ball_momentum = m_fluid * v.sum(0)
    n_dart = len(w.scene.rigids[0].local_points)
    print(f"adhesion {adhesion:.2f}, r = {r * 1000:.1f} mm, dart {m_dart * 1000:.1f} g ({n_dart} particles, "
          f"axis {DART_AXIS[1] - DART_AXIS[0]:.3f} m)")
    print(f"entry {SPEED:.2f} m/s -> exit {exit_speed:.2f} m/s ({100 * exit_speed / SPEED:.0f} %)")
    print(f"momentum lost by the dart {m_dart * (SPEED - exit_speed):.4f} kg m/s, received by the water "
          f"{np.linalg.norm(ball_momentum):.4f} kg m/s; ball drift {np.linalg.norm(v.mean(0)) * 100:.2f} cm/s")
    print(f"water outside the ball: {out.sum()} particles ({100 * out.mean():.2f} %), {near_dart.sum()} riding "
          f"with the dart, farthest {dist.max() * 100:.1f} cm from the ball centre")
    assert exit_speed > 0.75 * SPEED, "the dart lost too much speed in the water"
    print("ok")


if __name__ == "__main__":
    def option(name, default):
        return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default

    main(option("--radius", 0.002), option("--adhesion", 0.0))
