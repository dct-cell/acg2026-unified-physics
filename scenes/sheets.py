"""Garden: two sheets fall onto a hammock (cloth <-> cloth, no water).

The backyard's striped hammock hangs from its four posts. A sheet of blue denim is let go above
it, then a smaller one of mustard linen, each turned a little: they land on the hammock, drape over
its sides and over each other, and the hammock sinks under each. Then one corner of the hammock
slips off its post and the three layers slide down onto the deck together, folding over themselves.
The sheets are separate cloths: they meet through the contacts between cloth particles
(physics/contact.py), which also keep one sheet from passing through itself.

The solver has no air. A sheet dropped flat would arrive at 5 m/s like a board and bounce off the
hammock; `air_drag` (the solver's global velocity damping, which here acts on cloth only, there being
nothing else) lets it sink at a sheet's pace instead.
"""

import numpy as np

from acgsim.geometry.shapes import grid_cloth
from acgsim.scene import PLANE, Cloth, Collider, Scene, SimParams
from scenes.looks import garden

POST_HEIGHT = 0.85
CORNER_PULL = 0.85                # the hammock's corners end at this fraction of the flat sheet's half size
SIZE = 1.2                        # m, the hammock
RELEASE_TIME = 6.0                # its front-right corner slips off the post
FRONT_RIGHT = 1                   # index into the corner list of grid_cloth: (+x, -y)
# name, edge (m), centre (x, y), height it is held at (above the frame), turn about the vertical
# (degrees), areal density (kg/m^2), release (s)
FALLING = [
    ("denim", 1.25, (-0.03, 0.02), 2.3, 45.0, 0.45, 0.8),   # diagonal: its corners hang over the hammock's sides
    ("linen", 1.0, (0.06, -0.04), 2.45, 12.0, 0.3, 2.8),
]
BLUE, MUSTARD = (0.07, 0.17, 0.46), (0.95, 0.55, 0.05)

# One continuous view from the front (60 fps simulation: step 2 is real time at 30 fps, step 1 a 2x
# slow motion), following the pile down when the hammock tips.
_CAMERA = {
    "mode": "keys",
    "fstop": 5.6,
    "keys": [
        {"frame": 42,  "location": (0.10, -3.05, 1.50), "target": (0.02, 0.05, 0.92), "lens": 36.0},
        {"frame": 350, "location": (0.20, -2.80, 1.32), "target": (0.05, 0.02, 0.72), "lens": 38.0},
        {"frame": 430, "location": (0.40, -2.55, 1.15), "target": (0.30, -0.25, 0.30), "lens": 33.0},
        {"frame": 570, "location": (0.50, -2.55, 1.20), "target": (0.40, -0.40, 0.12), "lens": 31.0},
    ],
}
SHOTS = [
    {"name": "layers", "frames": "42:360:2", "transition": "cut", "camera": _CAMERA},
    {"name": "slip",   "frames": "360:480:1", "transition": "cut", "camera": _CAMERA},   # 2x slow motion
    {"name": "pile",   "frames": "480:570:2", "transition": "cut", "camera": _CAMERA},
]


def smoothstep(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def falling_sheet(edge, centre, height, turn, d):
    """A flat square sheet, turned about the vertical, with its four corners as pins."""
    a = np.radians(turn)
    u, v = np.array([np.cos(a), np.sin(a), 0.0]), np.array([-np.sin(a), np.cos(a), 0.0])
    origin = np.array([centre[0], centre[1], height]) - 0.5 * edge * (u + v)
    n = int(round(edge / d))
    return grid_cloth(edge, edge, n, n, origin=origin, axis_u=u, axis_v=v)


def build(radius: float = 0.002, sheet_scale: float = 1.0, friction: float = 0.35, second_drop: float = 2.8,
          air_drag: float = 3.0, sag: float = CORNER_PULL, release: bool = True) -> Scene:
    """sheet_scale: size of the two falling sheets relative to FALLING. friction: dynamic friction
    between the sheets (static is 1.4 times it). second_drop: when the second sheet is let go (s).
    air_drag: velocity damping (1/s; a falling sheet's terminal speed is g / air_drag). sag: where the
    hammock's corners end, as a fraction of the flat sheet's half size (1: taut and flat)."""
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=max(16, round(16 * 0.0045 / radius)),  # as the backyard: motion below one radius per substep
        iterations=3,
        cloth_iterations=2,
        friction_static=1.4 * friction,
        friction_dynamic=friction,
        damping=air_drag,
        domain_min=(-2.4, -2.4, -0.02),
        domain_max=(2.4, 2.4, 2.6),
        settle_time=0.7,          # the hammock comes to rest before the first sheet falls
        settle_damping=6.0,
    )
    sc = Scene(prm, name="sheets")
    d = 2.0 * radius

    n = int(round(SIZE / d))
    verts, tris, corners = grid_cloth(SIZE, SIZE, n, n, origin=(-SIZE / 2, -SIZE / 2, POST_HEIGHT),
                                      axis_u=(1, 0, 0), axis_v=(0, 1, 0))
    c0 = verts[corners].copy()
    c1 = c0 * np.array([sag, sag, 1.0])

    def pins(t, c0=c0, c1=c1):
        a = smoothstep(t / 0.5)
        return (1 - a) * c0 + a * c1

    sc.add_cloth(Cloth(verts, tris, areal_density=0.35, stretch_compliance=2e-4, bend_compliance=1.0,
                       pinned=corners, long_range_slack=0.08, pin_motion=pins, name="hammock"))
    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="deck", friction=0.4))

    drops = [(name, edge * sheet_scale, centre, height, turn, density, second_drop if k == 1 else t)
             for k, (name, edge, centre, height, turn, density, t) in enumerate(FALLING)]
    for k, (name, edge, centre, height, turn, density, t) in enumerate(drops, start=1):
        v, f, held = falling_sheet(edge, centre, height, turn, d)
        # held flat by its corners above the frame, then let go (no long-range attachments: once
        # released nothing ties it to where it hung)
        sc.add_cloth(Cloth(v, f, areal_density=density, stretch_compliance=5e-4, bend_compliance=1.0,
                           pinned=held, long_range=False, name=name))
        sc.at(t, lambda world, k=k: world.release_pins(k, [0, 1, 2, 3]))
    if release:
        sc.at(RELEASE_TIME, lambda world: world.release_pins(0, [FRONT_RIGHT]))

    first = _CAMERA["keys"][0]
    sc.render = garden(
        preview_camera={"pos": first["location"], "look": first["target"]},
        camera={"location": first["location"], "target": first["target"], "lens": first["lens"],
                "fstop": _CAMERA["fstop"]},
        camera_keys=_CAMERA["keys"],
        shots=SHOTS,
        posts=[[float(x), float(y), POST_HEIGHT] for x, y, _ in c1],
        rigging={"offset": 0.08, "rope": 0.0055, "ring": 0.022},
        # the hammock keeps the garden's stripes; the falling sheets are plain, so the layers read apart
        # (the garden's own linen, tinted: only textures that scripts/fetch_assets.py provides)
        cloth_looks=[{}, {"stripes": None, "tint": BLUE, "sheen": 0.15, "translucency": 0.0, "uv_scale": 12.0},
                     {"stripes": None, "tint": MUSTARD, "sheen": 0.15, "translucency": 0.0}],
    )
    return sc
