"""Morning floor: a cloth is laid over a still life, then pulled away (rigid <-> cloth, no water).

A pyramid of painted blocks with a rubber duck on top, a large ball and a second duck stand on a
wooden floor. A red cloth held by its four corners is lowered over them: the bodies hold it up and
it takes their shapes. Then the cloth is pulled away by one edge and takes the duck, the ball and
the top of the pyramid with it. First the bodies shape the cloth, then the cloth moves the bodies:
every contact is a constraint between a body's particle and a cloth triangle
(physics/thin_shell.py), with friction, shared by inverse mass.

The hands are not shown. The four corners are pinned and follow `corners(t)`; the two at the back
are let go once the cloth lies, the two at the front do the pulling.
"""

import numpy as np

from acgsim.geometry.shapes import grid_cloth, icosphere, rigid_from_mesh, rigid_from_model, rotation_matrix
from acgsim.scene import Cloth, Scene, SimParams
from scenes.looks import morning
from scenes.studio import DUCK, ROOT
from scenes.toys import floor, on_floor, pyramid, rubber

HELD = 0.95                       # m, the height the cloth is held at before it is lowered
LOWER = (0.5, 1.9)                # s: the corners come down, slowly: the cloth is laid, not dropped
LET_GO = 2.1                      # s: the back corners (-x) are let go
PULL = (3.4, 5.0)                 # s: the front corners (+x) pull the cloth away
RED = (0.36, 0.018, 0.028)       # deep: a bright red washes out to pink in the sun

# Three quarters from the front right, a little above the still life.
CAMERA = {"location": (1.28, -1.82, 0.80), "target": (0.30, 0.0, 0.16), "lens": 36.0, "fstop": 5.6}
# 60 fps simulation: step 2 is real time at 30 fps, step 1 a 2x slow motion.
SHOTS = [
    {"name": "cover", "frames": "30:204:2", "transition": "cut", "camera": {"mode": "static", **CAMERA}},
    {"name": "pull",  "frames": "204:300:1", "transition": "cut", "camera": {"mode": "static", **CAMERA}},  # 2x
    {"name": "after", "frames": "300:372:2", "transition": "cut", "camera": {"mode": "static", **CAMERA}},
]


def smoothstep(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def build(radius: float = 0.002, size: float = 1.25, cloth_density: float = 0.2, friction: float = 0.5,
          pull: float = 1.3, slack: float = 0.72) -> Scene:
    """size: edge of the square cloth (m). cloth_density: its areal density (kg/m^2). friction: static
    friction between cloth and bodies (dynamic is 0.7 of it). pull: how far the front edge is pulled
    (m). slack: where the corners are set down, as a fraction of the flat cloth's half size (less: more
    cloth to drape)."""
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=max(16, round(16 * 0.0045 / radius)),  # as the backyard: motion below one radius per substep
        iterations=3,
        cloth_iterations=2,
        friction_static=friction,
        friction_dynamic=0.7 * friction,
        domain_min=(-2.0, -2.0, -0.05),
        domain_max=(3.6, 2.0, 2.0),
        settle_time=0.4,          # the stack and the held cloth come to rest before the first shot
        settle_damping=6.0,
    )
    sc = Scene(prm, name="drape")
    d = 2.0 * radius
    floor(sc)

    # ---- the still life: a pyramid broad enough to carry the cloth, a duck on it, a ball, a duck
    gap = 1.25 * radius           # a resting particle's height above the floor
    z = pyramid(sc, 3, seed=5)
    top = rigid_from_model(DUCK, size=0.1, spacing=d, density=250, position=(0.0, 0.0, 0.0),
                           rotation=rotation_matrix((0, 0, 1), 150.0), name="duck_top", root=ROOT)
    sc.add_rigid(on_floor(top, z))
    v, f = icosphere(0.1, 3)
    ball = rigid_from_mesh(v, f, d, 200.0, (-0.34, -0.12, 0.0), name="ball")
    ball.material = rubber((0.92, 0.90, 0.84))
    sc.add_rigid(on_floor(ball, gap))
    side = rigid_from_model(DUCK, size=0.13, spacing=d, density=250, position=(0.32, 0.16, 0.0),
                            rotation=rotation_matrix((0, 0, 1), 215.0), name="duck_side", root=ROOT)
    sc.add_rigid(on_floor(side, gap))

    # ---- the cloth: held flat above, lowered, pulled away by its +x edge
    n = int(round(size / d))
    verts, tris, held = grid_cloth(size, size, n, n, origin=(-size / 2, -size / 2, HELD),
                                   axis_u=(1, 0, 0), axis_v=(0, 1, 0))
    c0 = verts[held].copy()       # corners (-x,-y), (+x,-y), (-x,+y), (+x,+y)
    front = c0[:, 0] > 0

    def corners(t, c0=c0, front=front):
        down = smoothstep((t - LOWER[0]) / (LOWER[1] - LOWER[0]))
        away = smoothstep((t - PULL[0]) / (PULL[1] - PULL[0]))
        p = c0.copy()
        p[:, :2] *= 1.0 - (1.0 - slack) * down                      # set down closer in: slack to drape
        p[:, 2] = HELD + (1.5 * radius - HELD) * down
        p[front, 0] += pull * away                                   # the pull, lifted off the floor
        p[front, 2] += 0.25 * np.sin(np.pi * np.clip(away, 0.0, 1.0) * 0.5)
        return p

    sc.add_cloth(Cloth(verts, tris, areal_density=cloth_density, stretch_compliance=5e-4, bend_compliance=1.0,
                       pinned=held, long_range=False, pin_motion=corners, name="cloth"))
    back = [int(k) for k in np.nonzero(~front)[0]]
    sc.at(LET_GO, lambda world: world.release_pins(0, back))

    sc.render = morning(
        cloth={"texture": "rough_linen", "tint": RED, "stripes": None, "sheen": 0.08, "uv_scale": 6.0,
               "thickness": 0.003},
        preview_camera={"pos": CAMERA["location"], "look": CAMERA["target"]},
        camera=CAMERA,
        shots=SHOTS,
    )
    return sc
