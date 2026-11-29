"""Slow-motion water balloon: a dart pops a hanging, water-filled latex balloon.

The latex is a closed cloth (icosphere) whose rest shape is half the size of the filled balloon
(pre_tension 0.5), so it is strongly stretched and squeezes the water. The dart is a *sharp* rigid
body: the triangle its tip penetrates is cut. From there the cloth's tearing model runs the crack
(edges next to a tear break at crack_strain), the stretched rubber peels back to the knot faster
than the water can fall, and for a moment the water keeps the balloon's shape before it splashes
onto the deck. Intact latex never tears by itself (tear_strain is out of reach), so the dart decides
when and where the balloon bursts. With less pre-stretch the same hole only leaks a jet, as a
real under-inflated balloon does.

Time line (seconds; written at 480 frames per second = 16x slow motion played at 30 fps)
  0.00 - 0.20  pre-roll: the neck is gathered into the knot and the balloon settles (damped)
  0.25         the dart is thrown from the right
  ~0.29        it pierces the latex: the crack runs, the rubber snaps back      (rigid -> cloth, tearing)
               the water keeps the balloon's shape for a moment, the dart ploughs into it (rigid <-> fluid)
  ~0.66        the water hits the deck and splashes
"""

from pathlib import Path

import numpy as np

from acgsim.geometry.shapes import icosphere, rigid_from_points, rotation_matrix
from acgsim.scene import PLANE, Cloth, Collider, Scene, SimParams
from scenes.looks import garden

ROOT = Path(__file__).resolve().parents[1]
DART = ROOT / "assets/models/dart/dart.glb"  # python scripts/make_dart.py

CENTER = np.array([0.0, 0.0, 0.75])
KNOT_ANGLE = 14.0          # degrees around the top that are tied off (pinned) ...
KNOT_GATHER = 0.3          # ... and gathered to this fraction of their radius (the neck)
THROW_TIME = 0.25
DART_START = CENTER + np.array([0.30, -0.06, 0.01])
DART_SPEED = 6.0


def dart_points(d):
    """Dart particles in model coordinates (tip along +x): the shaft axis and the four flights."""
    pts = [(x, 0.0, 0.0) for x in np.arange(0.004, 0.13, d)]
    for x in np.arange(0.006, 0.034, d):
        for r in np.arange(0.007, 0.016, d):
            pts += [(x, r, 0.0), (x, -r, 0.0), (x, 0.0, r), (x, 0.0, -r)]
    return np.asarray(pts)


def build(radius: float = 0.0015, size: float = 0.075, pre_tension: float = 0.5, crack_strain: float = 0.95,
          stretch_compliance: float = 0.03) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=480,
        # A crack advances at most one edge (about 2r) per substep. It has to outrun the water: while
        # it runs, the still intact, stretched latex squeezes water out of the opening, so a slow crack
        # makes the water burst outwards instead of keeping the balloon's shape. ~20 m/s:
        substeps=max(2, round(0.02 / radius)),
        iterations=3,
        cloth_iterations=8,
        domain_min=(-1.0, -1.0, -0.02),
        domain_max=(1.0, 1.0, 1.3),
        fluid_cohesion=0.15,
        fluid_wall_friction=0.08,
        settle_time=0.2,
        settle_damping=25.0,
    )
    sc = Scene(prm, name="balloon")
    d = 2.0 * radius

    # latex: edge length about one particle spacing; the tied-off top is gathered into a neck
    level = int(np.clip(np.round(np.log2(1.05 * size / d)), 2, 6))
    verts, tris = icosphere(size, level, CENTER)
    knot = np.nonzero(verts[:, 2] - CENTER[2] > size * np.cos(np.radians(KNOT_ANGLE)))[0]
    k0 = verts[knot]
    top = k0.mean(axis=0)
    k1 = top + (k0 - top) * np.array([KNOT_GATHER, KNOT_GATHER, 0.0]) + np.array([0.0, 0.0, 0.012])

    def neck(t, k0=k0, k1=k1):
        a = min(max(t / 0.1, 0.0), 1.0)
        a = a * a * (3 - 2 * a)
        return (1 - a) * k0 + a * k1

    sc.add_cloth(Cloth(verts, tris, areal_density=0.3, stretch_compliance=stretch_compliance, bend_compliance=1.0,
                       pinned=knot, pin_motion=neck, pre_tension=pre_tension, tear_strain=10.0,
                       crack_strain=crack_strain, long_range=False, name="latex"))

    # water: lattice points inside, one shell thickness away from the latex
    k = int(np.ceil(size / d))
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3) * d
    inner = size - (prm.shell_thickness + 1.0) * radius
    sc.add_fluid_points(CENTER + g[(g ** 2).sum(1) < inner * inner])

    # the dart: thrown from the right at the balloon's centre, spinning slowly about its axis
    aim = (CENTER - DART_START) / np.linalg.norm(CENTER - DART_START)
    turn = np.cross([1.0, 0.0, 0.0], aim)  # the model's tip points along +x
    R = rotation_matrix(turn, np.degrees(np.arctan2(np.linalg.norm(turn), aim[0])))
    flight_time = np.linalg.norm(CENTER - DART_START) / DART_SPEED
    velocity = aim * DART_SPEED + np.array([0.0, 0.0, 0.5 * 9.81 * flight_time])  # aim off the gravity drop
    sc.add_rigid(rigid_from_points(dart_points(d), DART, density=3000, position=DART_START, rotation=R,
                                   velocity=velocity, angular_velocity=aim * 25.0, name="dart",
                                   release_time=THROW_TIME, sharp=True, root=ROOT))

    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="deck", friction=0.4))
    knot_top = k1.mean(axis=0) + np.array([0.0, 0.0, 0.004])
    sc.render = garden(
        preview_camera={"pos": (0.6, -0.9, 0.85), "look": (0.0, 0.0, 0.55)},
        camera={"location": (-0.05, -0.8, 0.76), "target": (0.03, 0.0, 0.76), "lens": 50.0, "fstop": 2.8},
        camera_keys=[  # on the balloon until the water falls, then tilt down with it to the splash
            {"frame": 175, "location": (-0.05, -0.8, 0.76), "target": (0.03, 0.0, 0.76), "lens": 50.0},
            {"frame": 310, "location": (-0.1, -1.05, 0.45), "target": (0.0, 0.0, 0.17), "lens": 40.0},
            {"frame": 480, "location": (-0.12, -1.1, 0.42), "target": (0.0, 0.0, 0.08), "lens": 38.0},
        ],
        cloth={"style": "latex", "color": (0.42, 0.0, 0.004), "roughness": 0.3, "translucency": 0.25,
               "thickness": 0.0006},
        strings=[{"bottom": knot_top.tolist(), "top": (knot_top + [0.0, 0.0, 1.5]).tolist(), "radius": 0.0011,
                  "knot": 0.006}],
    )
    return sc
