"""Objects of different densities dropped into a glass tank (rigid <-> fluid two-way coupling).

The wooden crate (500 kg/m^3) and the foam ball (300 kg/m^3) float, the steel cube (7800 kg/m^3)
sinks: buoyancy is not scripted, it follows from the density constraint and the mass ratios.
"""

from acgsim.geometry.shapes import box_rigid, icosphere, rigid_from_mesh, rotation_matrix
from acgsim.scene import TANK, Collider, Scene, SimParams
from scenes.looks import studio


def build(radius: float = 0.006) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=10,
        iterations=3,
        domain_min=(-0.55, -0.35, -0.05),
        domain_max=(0.55, 0.35, 1.0),
    )
    sc = Scene(prm, name="floaters")
    d = 2 * radius
    sc.add_collider(Collider(TANK, a=(0.0, 0.0, 0.4), b=(0.5, 0.3, 0.4), name="tank", friction=0.2))
    sc.add_fluid_box((-0.5, -0.3, 0.0), (0.5, 0.3, 0.22))
    sc.add_rigid(box_rigid((0.08, 0.06, 0.04), d, density=500, position=(-0.25, 0.0, 0.5),
                           rotation=rotation_matrix((1, 1, 0), 25), name="wood_crate"))
    sc.add_rigid(box_rigid((0.05, 0.05, 0.05), d, density=7800, position=(0.05, -0.05, 0.55),
                           rotation=rotation_matrix((0, 1, 1), 40), name="steel_cube"))
    v, f = icosphere(0.06, 2)
    sc.add_rigid(rigid_from_mesh(v, f, d, density=300, position=(0.28, 0.08, 0.6), name="foam_ball"))
    sc.render = studio(
        preview_camera={"pos": (0.9, -1.3, 0.8), "look": (0.0, 0.0, 0.15)},
        camera={"location": (0.95, -1.25, 0.7), "target": (0.0, 0.0, 0.16), "lens": 40.0, "fstop": 5.6},
    )
    return sc
