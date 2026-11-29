"""Classic dam break in an open glass tank (fluid only)."""

from acgsim.scene import TANK, Collider, Scene, SimParams
from scenes.looks import studio


def build(radius: float = 0.006) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=6,
        iterations=3,
        domain_min=(-0.62, -0.32, -0.05),
        domain_max=(0.62, 0.32, 1.0),
    )
    sc = Scene(prm, name="dam_break")
    sc.add_collider(Collider(TANK, a=(0.0, 0.0, 0.45), b=(0.6, 0.3, 0.45), name="tank", friction=0.1))
    sc.add_fluid_box((-0.6, -0.3, 0.0), (-0.2, 0.3, 0.6))
    sc.render = studio(
        preview_camera={"pos": (1.4, -1.6, 1.0), "look": (0.0, 0.0, 0.25)},
        camera={"location": (1.3, -1.7, 1.0), "target": (0.0, 0.0, 0.22), "lens": 38.0, "fstop": 5.6},
    )
    return sc
