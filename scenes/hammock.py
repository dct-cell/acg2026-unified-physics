"""Water poured onto a sheet pinned at its four corners (the minimal fluid <-> cloth test)."""

from acgsim.geometry.shapes import grid_cloth
from acgsim.scene import PLANE, Cloth, Collider, Emitter, Scene, SimParams
from scenes.looks import garden


def build(radius: float = 0.006, pour_seconds: float = 2.5, size: float = 1.0) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=16,
        iterations=2,
        domain_min=(-1.2, -1.2, -0.05),
        domain_max=(1.2, 1.2, 1.6),
        fluid_cohesion=0.15,
        xsph=48.0,
    )
    sc = Scene(prm, name="hammock")
    n = int(round(size / (2.0 * radius)))
    z = 0.7
    verts, tris, corners = grid_cloth(size, size, n, n, origin=(-size / 2, -size / 2, z),
                                      axis_u=(1, 0, 0), axis_v=(0, 1, 0))
    sc.add_cloth(Cloth(verts, tris, areal_density=0.4, stretch_compliance=1e-3, bend_compliance=1.0,
                       pinned=corners, name="sheet"))
    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="ground", friction=0.3))
    sc.add_emitter(Emitter(center=(0.05, 0.0, 1.35), direction=(0, 0, -1), radius=0.05, speed=2.0,
                           start=0.2, stop=0.2 + pour_seconds), capacity=200_000)
    sc.render = garden(
        preview_camera={"pos": (1.5, -1.7, 1.3), "look": (0.0, 0.0, 0.5)},
        camera={"location": (-0.5, -2.4, 1.2), "target": (0.0, 0.0, 0.45), "lens": 38.0, "fstop": 4.0},
        posts=[[float(x), float(y), z] for x, y, _ in verts[corners]],
    )
    return sc
