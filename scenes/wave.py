"""Deck: a dam break of water alone, in a glass tank in the garden's sun (the talk's clip of the fluid).

The benchmark's scene (scenes/dam_break.py: the same tank, a column of water at one end) with the
light, the camera and the resolution of a film shot. The column collapses, the wave runs along the
tank and up its far wall, and falls back. Shown at quarter speed.

Where a splash is thrown out into a sheet only one or two particles thick, a particle surface shows
a lace of threads instead of water (the film's dam break does, on the far wall). The build arguments
are what decides how much of the water ends up like that, so that versions can be compared
(experiments/oral_water.sh):
  height, length  the column: its height sets the speed at the far wall (about 2 sqrt(g height)), its
                  length how thick the wave behind the front is;
  radius          how many particles thick a sheet of a given thickness is;
  cohesion, xsph  whether a thin sheet holds together and stretches into threads (the film's water:
                  0.1 and 6) or comes apart into drops (0);
  droplets        the surface leaves out particles with fewer neighbours than this, and the renderer
                  draws them as drops (the film's surfaces: 6, which takes out single threads only).
"""

import numpy as np

from acgsim.scene import Scene, SimParams
from scenes.looks import garden, prop
from scenes.studio import STUDIO_WATER, substeps, tank

HALF = (0.6, 0.3, 0.5)     # the tank's inside: 1.2 x 0.6 m as in scenes/dam_break.py, under 1 m of glass
SECONDS = (0.03, 1.7)      # from the first sag of the column until the wave is back at the near wall
SLOW = 4.0                 # times slower than real time
# Through the long pane, from the water's own height and a little from the far wall's side: the wave
# is seen in profile and runs up the wall on the viewer's right.
CAMERA = {"location": (0.55, -2.0, 0.47), "target": (0.02, 0.0, 0.45), "lens": 31.0, "fstop": 5.6}
# Plants well behind the tank and garden tools on the deck in front of it (props are not simulated).
DRESSING = [prop("planter_box_02", 0.3, 2.3, turn=-20.0), prop("potted_plant_01", -1.5, 1.7),
            prop("potted_plant_02", 1.7, 1.5), prop("garden_gloves_01", -0.42, -0.62, turn=40.0),
            prop("trowel_01", -0.12, -0.7, turn=-20.0, lift=0.047)]


def shots(fps):
    """One shot at this frame rate; it cannot be played slower than the frames allow."""
    step = max(1, round(fps / (30.0 * SLOW)))
    a, b = SECONDS
    return [{"name": "wave", "frames": f"{round(a * fps)}:{round(b * fps)}:{step}", "transition": "cut",
             "camera": {"mode": "static", **CAMERA}}]


def build(radius: float = 0.002, fps: int = 240, height: float = 0.4, length: float = 0.45,
          cohesion: float = 0.1, xsph: float = 6.0, droplets: int = 6) -> Scene:
    hx, hy, _ = HALF
    if not (0.0 < length < 2.0 * hx and height > 0.0):
        raise ValueError("the column has to fit in the tank")
    speed = max(4.0, 2.4 * float(np.sqrt(9.81 * height)))   # the front of a dam break: 2 sqrt(g height)
    prm = SimParams(
        radius=radius,
        fps=fps,
        substeps=substeps(radius, speed=speed, fps=fps),
        iterations=3,
        domain_min=(-hx - 0.02, -hy - 0.02, -0.05),
        domain_max=(hx + 0.02, hy + 0.02, 2.0),
        **{**STUDIO_WATER, "fluid_cohesion": cohesion, "xsph": xsph},
    )
    sc = Scene(prm, name="wave")
    sc.add_collider(tank(HALF))
    sc.add_fluid_box((-hx, -hy, 0.0), (-hx + length, hy, height))
    sc.render = garden(
        glass_tank=True,
        floor={"z": -0.009},     # under the tank's glass floor
        water={"absorption": (0.6, 0.88, 0.95), "density": 5.0},   # clear water this deep has a colour
        preview_camera={"pos": CAMERA["location"], "look": CAMERA["target"]},
        camera=CAMERA,
        shots=shots(fps),
        surface={"ghosts": ["tank"], "calm_blur": 1.5, "droplets": droplets},
        props=DRESSING,
    )
    return sc
