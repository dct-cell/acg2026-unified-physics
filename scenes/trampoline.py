"""Studio: a ball of water dropped onto a taut sheet (fluid <-> cloth).

A 0.8 m square of canvas is tied by its corners to four posts and pulled taut. A 3 l ball of water
falls 0.66 m onto it at 3.6 m/s and bursts: the sheet gives a few centimetres under the blow and
springs back, the water spreads over it in a sheet of its own and runs off its edges onto the
floor; what the dip holds sloshes as the canvas settles.
"""

import numpy as np

from acgsim.geometry.shapes import grid_cloth
from acgsim.scene import PLANE, Cloth, Collider, Scene, SimParams
from scenes.looks import studio
from scenes.studio import STUDIO_WATER, substeps

SIZE = 0.8                 # m, the sheet before it is pulled taut
POST_HEIGHT = 0.6
BALL = ((0.03, -0.02, 1.35), 0.09)   # centre, radius: 3.05 l

# From the front right and above the posts, looking down onto the sheet and the splash above it
# (60 fps sim: step 1 is 2x slow motion, step 2 real time)
CAMERA = {"location": (0.85, -1.45, 1.35), "target": (0.0, 0.0, 0.48), "lens": 30.0, "fstop": 5.6}
_SHOT_CAMERA = {"mode": "static", **CAMERA}
SHOTS = [
    {"name": "impact", "frames": "6:126:1", "transition": "cut", "camera": _SHOT_CAMERA},
    {"name": "settle", "frames": "126:300:2", "transition": "cut", "camera": _SHOT_CAMERA},
]


def build(radius: float = 0.0015) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=substeps(radius),
        iterations=2,
        cloth_iterations=4,
        domain_min=(-0.75, -0.75, -0.05),
        domain_max=(0.75, 0.75, 1.5),
        **{**STUDIO_WATER,
           # the floor is wetted as the backyard's deck is (scenes/backyard.py): a spill stays one puddle
           "fluid_adhesion": 0.15, "fluid_wall_friction": 0.3, "fluid_cloth_friction": 0.08},
    )
    sc = Scene(prm, name="trampoline")
    d = 2.0 * radius
    n = int(round(SIZE / d))
    verts, tris, corners = grid_cloth(SIZE, SIZE, n, n, origin=(-SIZE / 2, -SIZE / 2, POST_HEIGHT),
                                      axis_u=(1, 0, 0), axis_v=(0, 1, 0))
    # canvas (the backyard's compliance), 2 % shorter at rest than it is held, and never more than
    # 2 % farther from a corner than at rest: the water bursts on it instead of riding a soft sheet
    # down and being thrown back up in one piece
    sc.add_cloth(Cloth(verts, tris, areal_density=0.35, stretch_compliance=2e-4, bend_compliance=1.0,
                       pinned=corners, pre_tension=0.98, long_range_slack=0.02, name="sheet"))
    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="floor", friction=0.4))

    (cx, cy, cz), r = BALL
    k = int(np.ceil(r / d))
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3) * d
    sc.add_fluid_points(np.array([cx, cy, cz]) + g[(g ** 2).sum(1) < r * r])

    sc.render = studio(
        preview_camera={"pos": CAMERA["location"], "look": CAMERA["target"]},
        camera=CAMERA,
        shots=SHOTS,
        posts=[[float(x), float(y), POST_HEIGHT] for x, y, _ in verts[corners]],
        rigging={"offset": 0.08, "rope": 0.0045, "ring": 0.018},
        cloth={"style": "fabric", "texture": "rough_linen", "uv_scale": 3.0, "tint": (0.42, 0.55, 0.75),
               "wet_darken": 0.3},
    )
    return sc
