"""Studio: a dam break against obstacles (fluid <-> rigid, rigid <-> rigid).

A 0.5 m column of water collapses along a glass tank. The wave splits around a granite pillar
anchored to the floor, knocks over a stack of three pine blocks and lifts two rubber ducks off the
floor; blocks and ducks float on to the far wall and back. Nothing is scripted after t = 0: the
loose bodies move only through the two-way coupling with the water and their contacts with each
other, the pillar, the floor and the glass. (A loose granite block of this size would slide: the
wave's drag, ~90 N, is several times the friction on its 7 kg.)
"""

import numpy as np

from acgsim.geometry.shapes import box_rigid, rigid_from_model, rotation_matrix
from acgsim.scene import Scene, SimParams
from scenes.looks import studio
from scenes.studio import DUCK, MATERIALS, ROOT, STUDIO_WATER, substeps, tank

HALF = (0.6, 0.3, 0.55)           # the tank's inside: 1.2 x 0.6 m, 1.1 m high (the wave runs ~0.9 m up its far wall)
COLUMN = ((-0.6, -0.3, 0.0), (-0.3, 0.3, 0.5))
ANCHORED = 1e9                    # release time of the pillar: never

# Single static view from the front right, a little above the water.
CAMERA = {"location": (0.5, -1.42, 0.72), "target": (-0.02, 0.0, 0.2), "lens": 28.0, "fstop": 5.6}
# name: from, to (seconds) and how many times slower than real time it is played. The whole thing is
# over in a second, so it is shown twice: at 2x, and then the wave alone at 4x (compile_film puts a
# card between them). "slosh" ends at 3 s: later, in the dying slosh, a duck can roll over and keep
# rolling (the water slides freely along bodies, so nothing damps a light body's turning).
SECONDS = {"collapse": (0.0, 2.0, 2.0), "slosh": (2.0, 3.0, 1.0), "replay": (0.05, 1.40, 4.0)}


def shots(fps):
    """The shot list at this frame rate; a shot cannot be played slower than its frames allow."""
    out = []
    for name, (a, b, slow) in SECONDS.items():
        step = max(1, round(fps / (30.0 * slow)))
        out.append({"name": name, "frames": f"{round(a * fps)}:{round(b * fps)}:{step}",
                    "transition": "cut", "camera": {"mode": "static", **CAMERA}})
    return out


def on_floor(body, gap):
    """Stand a body on the floor: its lowest particle `gap` above it."""
    R = np.asarray(body.rotation, float)
    lowest = (body.local_points @ R.T)[:, 2].min()
    body.position = (body.position[0], body.position[1], gap - lowest)
    return body


def build(radius: float = 0.002, fps: int = 240) -> Scene:
    """fps: frames written per second. 240 gives the replay its own frames instead of repeating the
    clip's (the solver takes the same number of substeps per second either way)."""
    prm = SimParams(
        radius=radius,
        fps=fps,
        substeps=substeps(radius, fps=fps),
        iterations=3,
        domain_min=(-0.62, -0.32, -0.05),
        domain_max=(0.62, 0.32, 1.4),
        **STUDIO_WATER,
    )
    sc = Scene(prm, name="dam_obstacles")
    d = 2.0 * radius
    sc.add_collider(tank(HALF))
    sc.add_fluid_box(*COLUMN)

    gap = 1.25 * radius
    pillar = box_rigid((0.06, 0.06, 0.16), d, density=2700, position=(0.02, -0.1, 0.0),
                       rotation=rotation_matrix((0, 0, 1), 15), name="pillar")
    pillar.material = MATERIALS["granite"]
    pillar.release_time = ANCHORED
    sc.add_rigid(on_floor(pillar, gap))
    z = 0.0
    for k in range(3):  # the stack: each block resting on the one below
        block = box_rigid((0.045, 0.045, 0.045), d, density=500, position=(0.16, 0.15, 0.0),
                          rotation=rotation_matrix((0, 0, 1), 8 * k - 6), name=f"block{k}")
        block.material = MATERIALS["pine"]
        on_floor(block, gap + z)
        z += 0.09 + 0.25 * radius
        sc.add_rigid(block)
    for k, (x, y, turn) in enumerate(((0.36, 0.08, 150.0), (0.45, -0.15, 200.0))):
        duck = rigid_from_model(DUCK, size=0.1, spacing=d, density=250, position=(x, y, 0.0),
                                rotation=rotation_matrix((0, 0, 1), turn), name=f"duck{k}", root=ROOT)
        sc.add_rigid(on_floor(duck, gap))

    sc.render = studio(
        preview_camera={"pos": CAMERA["location"], "look": CAMERA["target"]},
        camera=CAMERA,
        shots=shots(fps),
        surface={"ghosts": ["tank"]},
    )
    return sc
