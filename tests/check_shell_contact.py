"""Check: a pinned sheet holds a resting block of water and a dropped rigid body (no tunnelling).

Run:  .venv/bin/python tests/check_shell_contact.py [--particles-only] [--snap image.png]
Prints how much water leaked below the sheet and whether the rigid box stayed on top.
--particles-only disables the triangle contact (cloth then only collides through its particles),
the baseline that the triangle contact is compared against in the report.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init("gpu")
from acgsim.geometry.shapes import box_rigid, grid_cloth  # noqa: E402
from acgsim.scene import CLOTH, FLUID, PLANE, Cloth, Collider, Scene, SimParams  # noqa: E402
from acgsim.world import World  # noqa: E402


def main(frames: int = 90, particles_only: bool = False, snap: str = ""):
    r = 0.006
    prm = SimParams(radius=r, fps=60, substeps=16, iterations=2,
                    domain_min=(-0.7, -0.7, -0.05), domain_max=(0.7, 0.7, 1.6))
    sc = Scene(prm, "shell_check")
    n = int(round(1.0 / (2 * r)))
    v, t, corners = grid_cloth(1.0, 1.0, n, n, (-0.5, -0.5, 0.6), (1, 0, 0), (0, 1, 0))
    sc.add_cloth(Cloth(v, t, areal_density=0.4, stretch_compliance=1e-3, bend_compliance=1.0, pinned=corners))
    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1)))
    sc.add_fluid_box((-0.2, -0.2, 0.63), (0.2, 0.2, 0.83))
    sc.add_rigid(box_rigid((0.05, 0.05, 0.05), 2 * r, density=2000, position=(0.25, 0.25, 1.4)))
    w = World(sc)
    if particles_only:
        w.shell = None
        w.contacts.skip_shell_pairs = False
    for _ in range(frames):
        w.step_frame()
    if snap:
        from viewer.snapshot import Snapshotter

        Snapshotter(w, {"pos": (1.25, -1.25, 0.75), "look": (0.0, 0.0, 0.3)}, res=(960, 720)).save(snap)
    x = w.x.to_numpy()[: w.n]
    ph = w.phase.to_numpy()[: w.n]
    sheet_min = x[ph == CLOTH][:, 2].min()
    fl = x[ph == FLUID]
    leaked = (fl[:, 2] < sheet_min - 0.01).mean()
    box_z = w.rigid.transforms()[0][0][2]
    print(f"sag {0.6 - sheet_min:.3f} m | water below sheet {100 * leaked:.1f}% | box z {box_z:.3f} "
          f"(sheet lowest point {sheet_min:.3f}) -> {'OK' if box_z > sheet_min else 'TUNNELLED'}")


if __name__ == "__main__":
    main(particles_only="--particles-only" in sys.argv,
         snap=sys.argv[sys.argv.index("--snap") + 1] if "--snap" in sys.argv else "")
