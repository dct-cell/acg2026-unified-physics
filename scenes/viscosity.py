"""Studio: a duck-shaped blob of water, syrup, honey or slime dropped into a glass tank (viscosity).

One scene, one material per run (build's `material`). Water runs out flat in a quarter of a second
and syrup slumps into a puddle as fast; honey (nu = 3e-2 m^2/s, 30 000 times water's) slumps for
the whole eight seconds; slime keeps a sagging dome. Viscosity is XSPH velocity smoothing
(physics/fluid.py) at the rate that gives the material's kinematic viscosity nu = xsph h^2 / 22
(h^2 / 22: the Laplacian the smoothing applies, for the poly6 kernel's second moment 3 h^2 / 11),
with enough substeps that it stays below one full smoothing per substep. The water is the hero
scenes' (scenes/balloon.py WATER); the other materials change nothing about it.
"""

import numpy as np

from acgsim.geometry.shapes import rigid_from_model, rotation_matrix
from acgsim.scene import Scene, SimParams
from scenes.looks import studio
from scenes.studio import DUCK, ROOT, STUDIO_WATER, substeps, tank

HALF = (0.2, 0.15, 0.15)          # the tank's inside: 0.4 x 0.3 m, 0.3 m high
DROP = 0.03                       # m, the blob's lowest point above the floor: gravity, not the impact, shapes it
# nu (m^2/s: golden syrup, thick honey, toy slime), cohesion, adhesion, wall friction; colour of the
# light the material lets through and its density for the renderer's absorbing volume (water: the
# studio's). A blob this size slumps within a frame below ~1e-2 m^2/s and over seconds near 1e-1.
MATERIALS = {
    "water": None,
    "syrup": {"nu": 3e-3, "cohesion": 0.15, "adhesion": 0.1, "friction": 0.5, "color": (0.96, 0.78, 0.42), "density": 8.0},
    "honey": {"nu": 3e-2, "cohesion": 0.2, "adhesion": 0.2, "friction": 0.8, "color": (0.95, 0.55, 0.12), "density": 20.0},
    "slime": {"nu": 6e-2, "cohesion": 0.35, "adhesion": 0.35, "friction": 1.0, "color": (0.45, 0.95, 0.3), "density": 12.0},
}

CAMERA = {"location": (0.07, -0.47, 0.21), "target": (0.0, 0.0, 0.045), "lens": 45.0, "fstop": 8.0}
SHOTS = [{"name": "drop", "frames": "0:480:2", "transition": "cut", "camera": {"mode": "static", **CAMERA}}]


def build(radius: float = 0.002, material: str = "water") -> Scene:
    m = MATERIALS[material]
    h = 4.0 * radius
    if m is None:
        fluid = dict(STUDIO_WATER, substeps=substeps(radius))
    else:
        xsph = m["nu"] * 22.0 / (h * h)
        fluid = dict(STUDIO_WATER, xsph=xsph, substeps=max(substeps(radius), int(np.ceil(xsph / 60.0))),
                     vorticity=0.0, fluid_cohesion=m["cohesion"], fluid_cohesion_fade=None,
                     fluid_adhesion=m["adhesion"], fluid_wall_friction=m["friction"])
    prm = SimParams(
        radius=radius,
        fps=60,
        iterations=3,
        domain_min=(-0.22, -0.17, -0.05),
        domain_max=(0.22, 0.17, 0.5),
        **fluid,
    )
    sc = Scene(prm, name="viscosity")
    d = 2.0 * radius
    sc.add_collider(tank(HALF))
    # the duck's shape filled with fluid: the lattice points inside its mesh, facing the camera
    shape = rigid_from_model(DUCK, size=0.12, spacing=d, density=1000, position=(0, 0, 0), root=ROOT)
    pts = shape.local_points @ rotation_matrix((0, 0, 1), -20.0).T
    sc.add_fluid_points(pts + np.array([0.0, 0.0, DROP - pts[:, 2].min()]))

    water = {} if m is None else {"water": {"absorption": m["color"], "density": m["density"]}}
    sc.render = studio(
        preview_camera={"pos": CAMERA["location"], "look": CAMERA["target"]},
        camera=CAMERA,
        shots=SHOTS,
        surface={"ghosts": ["tank"]},
        **water,
    )
    return sc
