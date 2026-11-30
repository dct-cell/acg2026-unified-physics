"""Rigid bodies of several materials: the body frame sits at the centre of mass.

Run:  .venv/bin/python tests/test_rigid_frame.py [arch]

A dumbbell (a heavy and a light cluster, mass ratio 40) is launched by World.release_body with a
linear and an angular velocity, in free flight. Its centre of mass must follow the discrete
ballistic path, and it must spin at the launch rate. The two bugs this guards against are large:
lever arms from the plain particle mean add omega x (c - mean) = 0.34 m/s (17 cm after 0.5 s), and
float32 sums of absolute positions in shape matching drifted the body by 14 cm. What remains is
float32 resolution (1e-7 m at 1 m height, amplified by the velocity update v = dx / dt at 1200
substeps/s): about 3 mm here, less than 1 mm when the same flight starts near the origin.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")
from acgsim.geometry.shapes import _rigid, box_mesh  # noqa: E402
from acgsim.scene import Scene, SimParams  # noqa: E402
from acgsim.world import World  # noqa: E402


def main():
    r = 0.01
    d = 2 * r
    g = np.arange(3) * d
    cluster = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    points = np.concatenate([cluster, cluster + [0.12, 0.0, 0.0]])
    density = np.r_[np.full(27, 8000.0), np.full(27, 200.0)]
    v0, w0 = np.array([0.5, 0.2, 2.0]), np.array([0.0, 0.0, 6.0])
    body = _rigid(points, *box_mesh((0.08, 0.02, 0.02)), 1000.0, position=(0.0, 0.0, 1.0), rotation=None,
                  velocity=v0, angular_velocity=w0, name="dumbbell", particle_density=density)
    body.release_time = 1e-6  # released (launched) at the second substep, like a thrown dart
    prm = SimParams(radius=r, fps=60, substeps=20, iterations=2, domain_min=(-3, -3, -3), domain_max=(3, 3, 3))
    sc = Scene(prm, "dumbbell")
    sc.add_rigid(body)
    w = World(sc)
    com_frame = np.average(points, axis=0, weights=density) - points.mean(axis=0)
    assert np.abs(body.local_points.mean(axis=0) + com_frame).max() < 1e-12, "body frame not at the centre of mass"

    c0 = w.rigid.transforms()[0][0].astype(np.float64)
    frames = 30
    for _ in range(frames):
        w.step_frame()
    n = frames * prm.substeps - 1  # substeps after the launch
    dt = w.dt
    gravity = np.asarray(prm.gravity)
    expected = c0 + n * dt * v0 + dt * dt * gravity * n * (n + 1) / 2  # v += g dt; x += v dt
    com, R = w.rigid.transforms()
    err = np.linalg.norm(com[0] - expected)
    angle = np.arctan2(R[0][1, 0], R[0][0, 0]) % (2 * np.pi)
    turned = (w0[2] * n * dt) % (2 * np.pi)
    print(f"centre of mass after {n * dt:.3f} s: error {err * 1e3:.3f} mm | spin {angle:.4f} rad vs {turned:.4f} rad")
    assert err < 5e-3, "centre of mass left the ballistic path"
    assert abs(angle - turned) < 0.02 * w0[2] * n * dt, "spin rate changed"
    print("ok")


if __name__ == "__main__":
    main()
