"""Slow-motion water balloon: a dart pops a hanging, water-filled latex balloon above a tub of water.

The latex is a closed cloth (icosphere) whose rest shape is half the size of the filled balloon
(pre_tension 0.5), so it is strongly stretched and squeezes the water. The dart is a *sharp* rigid
body: the triangle its tip penetrates is cut. From there the cloth's tearing model runs the crack
(edges next to a tear break at crack_strain), the stretched rubber peels back to the knot faster
than the water can fall, and for a moment the water keeps the balloon's shape. Then the ball of
water falls into a wooden tub: a crater opens, a crown of water rises at its rim and the crater's
collapse throws up a central (Worthington) jet. Intact latex never tears by itself (tear_strain is
out of reach), so the dart decides when and where the balloon bursts. With less pre-stretch the same
hole only leaks a jet, as a real under-inflated balloon does.

Time line (seconds; written at 480 frames per second = 16x slow motion played at 30 fps)
  0.00 - 0.20  pre-roll: the neck is gathered into the knot, balloon and tub water settle (damped)
  0.25         the dart is thrown from the right
  ~0.29        it pierces the latex: the crack runs, the rubber snaps back      (rigid -> cloth, tearing)
               the water keeps the balloon's shape for a moment, the dart ploughs into it (rigid <-> fluid)
  ~0.78        the ball of water hits the water in the tub at ~5 m/s: crater, crown, then the central jet
"""

from pathlib import Path

import numpy as np

from acgsim.geometry.shapes import icosphere, rigid_from_points, rotation_matrix
from acgsim.scene import PLANE, TUB, Cloth, Collider, Scene, SimParams
from scenes.looks import garden, prop

ROOT = Path(__file__).resolve().parents[1]
DART = ROOT / "assets/models/dart/dart.glb"            # python scripts/make_dart.py
TUB_MODEL = ROOT / "assets/models/wooden_bucket_02/wooden_bucket_02.gltf"

# The balloon hangs off the tub's axis: the burst sends the water off at ~0.2 m/s towards +x and
# ~0.07 m/s towards -y (measured at r = 1 and 2 mm; the latex peels away from the dart's side first),
# so that it lands in the middle (within ~1 cm at r = 2 mm).
BALLOON_X = -0.085
CENTER = np.array([BALLOON_X, 0.03, 1.4])
KNOT_ANGLE = 14.0          # degrees around the top that are tied off (pinned) ...
KNOT_GATHER = 0.3          # ... and gathered to this fraction of their radius (the neck)
THROW_TIME = 0.25
DART_START = CENTER + np.array([0.30, -0.06, 0.01])
DART_SPEED = 6.0
# the inside of the wooden tub (measured on its mesh): floor top, inner radius at the floor and the rim
TUB_FLOOR, TUB_R0, TUB_R1, TUB_RIM = 0.034, 0.224, 0.290, 0.35
TUB_WATER = 0.20           # depth of the water standing in the tub: the crown stays in, the jet rises over the rim
# The water (also of tests/check_dart.py): weak cohesion, which fades out in thin filaments so that the
# water a solid drags along breaks up into drops instead of trailing a long thread
WATER = {"fluid_cohesion": 0.15, "fluid_cohesion_fade": (0.2, 0.5), "fluid_wall_friction": 0.08}

# Set dressing for the backgrounds of the low tub shots (impact looks to -x -y, jet to +x +y) and,
# out of reach of the splash, gloves and a trowel on the deck by the tub (the crown shot).
DRESSING = [prop("potted_plant_02", -1.2, -1.25), prop("planter_box_02", 1.1, 1.6, turn=-35.0),
            prop("potted_plant_01", 1.7, 0.9), prop("garden_gloves_01", -0.62, 0.55, turn=40.0),
            prop("trowel_01", -0.75, 0.38, turn=-20.0, lift=0.047)]

# The clip (make_video.py --shots): 480 frames per second, so every frame played at 30 fps is 16x
# slow motion and every second frame 8x. The sun is low behind the tub to the left of the front
# camera (azimuth ~ -145 deg): the replay and the tub shots look into it, so latex and water glow.
SHOTS = [
    {"name": "pop", "frames": "100:200:1", "transition": "cut",  # the dart flies in from the right
     "camera": {"mode": "static", "location": (BALLOON_X - 0.06, -0.95, 1.37), "target": (BALLOON_X + 0.06, 0.0, 1.40),
                "lens": 60.0, "fstop": 4.0}},
    {"name": "replay", "frames": "128:240:1", "transition": 0.3,  # backlit: the rubber peels, the dart exits
     "camera": {"mode": "static", "location": (BALLOON_X + 0.50, 0.78, 1.30), "target": (BALLOON_X, 0.0, 1.38),
                "lens": 55.0, "fstop": 4.0}},
    {"name": "fall", "frames": "190:364:2", "transition": "cut", "focus": "subject",  # 8x, following the water
     "camera": {"mode": "track", "subject": {"fluid_above": 0.45}, "offset": (-0.15, -0.95, 0.12),
                "aim": (0.0, 0.0, -0.07), "lens": 45.0, "smooth": 0.02, "ease": 0.04, "fstop": 4.0}},
    {"name": "impact", "frames": "352:480:1", "transition": "cut",  # low, into the sun: crater and crown
     "camera": {"mode": "keys", "keys": [  # just high enough to see the water's surface over the near rim
         {"frame": 352, "location": (0.60, 0.66, 0.60), "target": (0.0, 0.0, 0.34), "lens": 35.0},
         {"frame": 480, "location": (0.52, 0.57, 0.58), "target": (0.0, 0.0, 0.34), "lens": 38.0}],
         "fstop": 5.6}},
    {"name": "crown", "frames": "362:470:1", "transition": 0.3,  # replay from above
     "camera": {"mode": "static", "location": (-0.30, -0.62, 1.00), "target": (0.0, 0.0, 0.26), "lens": 42.0,
                "fstop": 5.6}},
    {"name": "jet", "frames": "470:640:1", "transition": "cut",  # the crater collapses into a central jet
     "camera": {"mode": "static", "location": (-0.55, -0.75, 0.58), "target": (0.0, 0.0, 0.36), "lens": 40.0,
                "fstop": 5.6}},
]


# The dart of scripts/make_dart.py (13 cm, tip along +x in model coordinates) as particles: its axis
# and a ring around the tungsten barrel, which gives the fluid the barrel's real thickness and the
# body a well-defined roll. Masses are those of a real ~20 g dart, so the centre of mass sits in the
# barrel. The flights are only drawn: a real flight is 0.4 mm thin and barely touches the water,
# while as particles it would be a 2r-thick plate that stops the dart inside the water ball.
DART_AXIS = (0.004, 0.127)            # first and last axis particle (x, m)
BARREL = (0.056, 0.100, 0.0036)       # tungsten barrel: x from, x to, radius
DART_MASS = {"point": 0.0010, "barrel": 0.0170, "shaft": 0.0015}  # kg (steel, tungsten, shaft + flights)


def dart_particles(r):
    """Particles (model coordinates) and per-particle densities of the dart for particle radius r."""
    d = 2.0 * r
    n = int(round((DART_AXIS[1] - DART_AXIS[0]) / d)) + 1
    axis = np.stack([np.linspace(*DART_AXIS, n), np.zeros(n), np.zeros(n)], 1)
    x0, x1, radius = BARREL
    ring_r = max(radius - r, 0.5 * d)  # fluid particles keep 2r from these centres: surface at ~radius
    nx = max(2, int(round((x1 - x0) / d)) + 1)
    na = max(4, int(round(2.0 * np.pi * ring_r / d)))
    xs, ang = np.linspace(x0, x1, nx), np.arange(na) * 2.0 * np.pi / na
    ring = np.stack([np.repeat(xs, na), ring_r * np.tile(np.cos(ang), nx), ring_r * np.tile(np.sin(ang), nx)], 1)
    pts = np.concatenate([axis, ring])
    part = np.where(pts[:, 0] > x1, "point", np.where(pts[:, 0] >= x0, "barrel", "shaft"))
    density = np.array([DART_MASS[p] / ((part == p).sum() * d ** 3) for p in part])
    return pts, density


def dart(r, position, velocity, angular_velocity=(0.0, 0.0, 0.0), release_time=0.0):
    """The dart as a sharp rigid body, its tip pointing along `velocity`."""
    aim = np.asarray(velocity, float) / np.linalg.norm(velocity)
    turn = np.cross([1.0, 0.0, 0.0], aim)  # the model's tip points along +x
    R = rotation_matrix(turn, np.degrees(np.arctan2(np.linalg.norm(turn), aim[0]))) if np.linalg.norm(turn) > 1e-12 \
        else np.eye(3)
    pts, density = dart_particles(r)
    return rigid_from_points(pts, DART, density=float(np.average(density)), particle_density=density,
                             position=position, rotation=R, velocity=velocity, angular_velocity=angular_velocity,
                             name="dart", release_time=release_time, sharp=True, root=ROOT)


def tub_water(d, depth=TUB_WATER):
    """Lattice points of the water in the tub, half a spacing away from the floor and the sloped wall."""
    g = np.arange(-TUB_R1, TUB_R1, d) + 0.5 * d
    x, y, h = (a.reshape(-1) for a in np.meshgrid(g, g, np.arange(0.5 * d, depth, d), indexing="ij"))
    slope = (TUB_R1 - TUB_R0) / (TUB_RIM - TUB_FLOOR)
    keep = np.hypot(x, y) < TUB_R0 + slope * h - 0.5 * d * np.hypot(1.0, slope)  # half a spacing from the wall
    return np.stack([x[keep], y[keep], TUB_FLOOR + h[keep]], 1)


def build(radius: float = 0.0015, size: float = 0.075, pre_tension: float = 0.5, crack_strain: float = 0.95,
          stretch_compliance: float = 0.03, tub_depth: float = TUB_WATER) -> Scene:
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
        domain_max=(1.0, 1.0, 2.0),
        **WATER,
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

    # water: lattice points inside the balloon, one shell thickness away from the latex, and in the tub
    k = int(np.ceil(size / d))
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3) * d
    inner = size - (prm.shell_thickness + 1.0) * radius
    sc.add_fluid_points(CENTER + g[(g ** 2).sum(1) < inner * inner])
    sc.add_fluid_points(tub_water(d, tub_depth))

    # the dart: thrown from the right at the balloon's centre, spinning slowly about its axis
    aim = (CENTER - DART_START) / np.linalg.norm(CENTER - DART_START)
    flight_time = np.linalg.norm(CENTER - DART_START) / DART_SPEED
    velocity = aim * DART_SPEED + np.array([0.0, 0.0, 0.5 * 9.81 * flight_time])  # aim off the gravity drop
    sc.add_rigid(dart(radius, DART_START, velocity, angular_velocity=aim * 25.0, release_time=THROW_TIME))

    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="deck", friction=0.4))
    sc.add_collider(Collider(TUB, a=(0, 0, TUB_FLOOR), b=(TUB_R0, TUB_R1, TUB_RIM - TUB_FLOOR), name="tub",
                             friction=0.5))
    knot_top = k1.mean(axis=0) + np.array([0.0, 0.0, 0.004])
    sc.render = garden(
        preview_camera={"pos": (1.3, -2.2, 1.2), "look": (0.0, 0.0, 0.85)},  # the balloon and the tub
        camera={"location": (BALLOON_X - 0.05, -0.85, 1.4), "target": (BALLOON_X + 0.03, 0.0, 1.4), "lens": 50.0,
                "fstop": 2.8},
        camera_keys=[  # on the balloon until the water falls, then down with it into the tub
            {"frame": 175, "location": (BALLOON_X - 0.05, -0.85, 1.4), "target": (BALLOON_X + 0.03, 0.0, 1.4),
             "lens": 50.0},
            {"frame": 370, "location": (-0.3, -1.0, 1.08), "target": (0.0, 0.0, 0.24), "lens": 35.0},
            {"frame": 640, "location": (-0.25, -0.92, 1.02), "target": (0.0, 0.0, 0.26), "lens": 37.0},
        ],
        shots=SHOTS,
        sun={"elevation": 42.0},  # a low sun would leave the water in the tub in the shadow of its wall
        cloth={"style": "latex", "color": (0.24, 0.0, 0.003), "stretched_color": (0.42, 0.0, 0.004),
               "roughness": 0.3, "translucency": 0.25, "thickness": 0.0006},  # relaxed rubber 0.6 mm thick
        strings=[{"bottom": knot_top.tolist(), "top": (knot_top + [0.0, 0.0, 1.5]).tolist(), "radius": 0.0011,
                  "knot": 0.006}],
        props=[{"path": str(TUB_MODEL.relative_to(ROOT)), "matrix": np.eye(4).tolist()}, *DRESSING],
    )
    return sc
