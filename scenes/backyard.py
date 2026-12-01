"""Hero scene "backyard": a watering can fills a hammock, rubber ducks drop in, a rope slips.

Time line (seconds)
  0.0 - 0.7   pre-roll (damped, before the first shot): the flat sheet's corners are drawn in to the
              posts and it droops into a hammock
  0.6 - 6.0   the watering can is tipped, pours (from ~0.9 s), is tipped further as it empties and
              set back; the water's weight stretches the canvas                    (fluid <-> cloth)
  2.4, 3.1, 3.8   rubber ducks are dropped in, splash and float                    (rigid <-> fluid)
  6.6         the front-right corner slips off its post: the hammock tips, the water cascades
              over the edge onto the deck and washes the ducks out                (rigid <-> cloth)
"""

from pathlib import Path

import numpy as np

from acgsim.geometry.shapes import grid_cloth, rigid_from_model, rotation_matrix
from acgsim.scene import PLANE, Cloth, Collider, Emitter, Scene, SimParams
from scenes.looks import garden, prop

ROOT = Path(__file__).resolve().parents[1]
CAN = ROOT / "assets/models/watering_can_metal_01/watering_can_metal_01.gltf"
DUCK = ROOT / "assets/models/rubber_duck_toy/rubber_duck_toy.gltf"

POST_HEIGHT = 0.85
CORNER_PULL = 0.85        # corners end at this fraction of the flat sheet's half size
RELEASE_TIME = 6.6        # the front-right corner slips off its post
FRONT_RIGHT = 1           # index into the corner list of grid_cloth: (+x, -y)

# The watering can, in the asset's (z-up, unscaled) model coordinates measured on its mesh. Its rose
# is taken off for rendering (the parts reaching into ROSE), so the open end of the spout pours one
# smooth stream.
CAN_SCALE = 1.3
SPOUT_END = np.array([0.0, -0.241, 0.158])      # centre of the open end of the spout
SPOUT_AXIS = np.array([0.0, -0.728, 0.685])     # the spout's direction there
SPOUT_RADIUS = 0.0095                           # inside radius of the opening
GRIP = np.array([0.0, 0.10, 0.17])              # the hand on the handle: the can turns about it
ROSE = [(-1.0, -1.0, -1.0), (1.0, -0.25, 1.0)]  # a box around the rose
# The pour: held ready, tipped until the water runs, tipped further as the can empties (which keeps
# the flow up), set back. The water leaves the spout at up to FLOW_SPEED (Torricelli for ~15 cm of
# head: ~0.8 l/s, ~4 l in all), and the can is placed so that the stream meets the water in the
# hammock at LANDING.
YAW = -35.0                                     # the spout points to -x, -y (front left)
READY_TILT, FLOW_TILT, POUR_TILT, EMPTY_TILT = 20.0, 50.0, 70.0, 82.0  # degrees, spout down
TILT_IN, TILT_OUT = (0.6, 1.1), (5.4, 6.0)      # seconds
FLOW_SPEED = 1.7                                # m/s
SPOUT_HEIGHT = 1.0                              # m, the end of the spout at POUR_TILT
LANDING = (-0.12, -0.02, 0.38)                  # m


def smoothstep(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


class WateringCan:
    """The can's pose and the stream it pours, as functions of time."""

    def __init__(self):
        self.grip = self._place()

    @staticmethod
    def tilt(t):
        empty = np.clip((t - TILT_IN[1]) / (TILT_OUT[0] - TILT_IN[1]), 0.0, 1.0)
        pour = POUR_TILT + (EMPTY_TILT - POUR_TILT) * empty
        held = smoothstep((t - TILT_IN[0]) / (TILT_IN[1] - TILT_IN[0]))
        held *= 1.0 - smoothstep((t - TILT_OUT[0]) / (TILT_OUT[1] - TILT_OUT[0]))
        return READY_TILT + (pour - READY_TILT) * held

    @staticmethod
    def rotation(tilt):
        return rotation_matrix((0, 0, 1), YAW) @ rotation_matrix((1, 0, 0), tilt)

    def _place(self):
        """Where the hand holds the can, so that at POUR_TILT the stream lands at LANDING."""
        R = self.rotation(POUR_TILT)
        v = FLOW_SPEED * R @ SPOUT_AXIS / np.linalg.norm(SPOUT_AXIS)
        t = (v[2] + np.sqrt(v[2] ** 2 + 2 * 9.81 * (SPOUT_HEIGHT - LANDING[2]))) / 9.81  # flight time
        end = np.array([LANDING[0] - v[0] * t, LANDING[1] - v[1] * t, SPOUT_HEIGHT])
        return end - R @ (CAN_SCALE * (SPOUT_END - GRIP))

    def matrix(self, t):
        R = self.rotation(self.tilt(t))
        M = np.eye(4)
        M[:3, :3] = CAN_SCALE * R
        M[:3, 3] = self.grip - R @ (CAN_SCALE * GRIP)
        return M

    def spout(self, t):
        """Centre and direction of the open end of the spout, and the speed of the water leaving it."""
        tilt = self.tilt(t)
        R = self.rotation(tilt)
        end = self.grip + R @ (CAN_SCALE * (SPOUT_END - GRIP))
        speed = FLOW_SPEED * np.sqrt(np.clip((tilt - FLOW_TILT) / (POUR_TILT - FLOW_TILT), 0.0, 1.0))
        return end, R @ SPOUT_AXIS, speed

# Set dressing, kept out of the way of the water (render props do not collide): it spills over the
# front-right edge (+x, -y) and spreads over the deck there. Behind the hammock a planter, a bed of
# flowers and a big potted plant, a table with chairs back left, gloves and a trowel by the front-left
# post.
DRESSING = [prop("planter_box_02", 0.2, 1.65), prop("shrub_01", 0.6, 2.4), prop("potted_plant_01", 1.45, 1.55),
            prop("planter_box_01", 1.85, 0.95, turn=90.0), prop("outdoor_table_chair_set_01", -1.65, 1.2, turn=20.0),
            prop("potted_plant_02", -1.55, -0.35), prop("potted_plant_04", -1.25, 0.55),
            prop("garden_gloves_01", -0.85, -0.75, turn=-30.0), prop("trowel_01", -0.72, -0.95, turn=65.0, lift=0.047)]

# The clip (make_video.py --shots): 60 frames per second, so every second frame played at 30 fps is
# real time and every frame 2x slow motion. Ducks land at ~2.9, 3.6 and 4.3 s, the corner slips at 6.6 s.
SHOTS = [
    {"name": "opening", "frames": "42:160:2", "transition": "cut",  # the hammock hangs, the can is tipped
     "camera": {"mode": "keys", "keys": [
         {"frame": 42, "location": (-0.55, -2.90, 1.30), "target": (0.0, 0.0, 0.60), "lens": 40.0},
         {"frame": 160, "location": (-0.42, -2.45, 1.15), "target": (0.0, 0.0, 0.68), "lens": 42.0}]}},
    {"name": "ducks", "frames": "160:272:1", "transition": "cut",  # 2x: three ducks splash into the hammock
     "camera": {"mode": "static", "location": (-0.50, -1.30, 1.05), "target": (0.0, 0.0, 0.45), "lens": 50.0,
                "fstop": 4.0}},
    {"name": "pour", "frames": "280:352:1", "transition": "cut",  # 2x: side-on to the stream, which ends
     "camera": {"mode": "static", "location": (0.83, -0.40, 1.02), "target": (-0.03, 0.10, 0.48), "lens": 42.0,
                "fstop": 4.0}},                                     # (seen over the hammock's right edge)
    {"name": "slip", "frames": "360:470:1", "transition": "cut",  # 2x, low at the corner that slips
     "camera": {"mode": "static", "location": (1.25, -1.35, 0.25), "target": (0.25, -0.25, 0.40), "lens": 28.0,
                "fstop": 5.6}},
    {"name": "cascade", "frames": "396:480:1", "transition": 0.3,  # 2x replay from the side
     "camera": {"mode": "static", "location": (2.00, 0.45, 0.62), "target": (0.15, -0.15, 0.40), "lens": 30.0}},
    {"name": "aftermath", "frames": "470:600:2", "transition": "cut",  # the wet deck, the ducks washed out
     "camera": {"mode": "keys", "keys": [
         {"frame": 470, "location": (-0.90, -2.20, 1.60), "target": (0.20, -0.30, 0.20), "lens": 30.0},
         {"frame": 600, "location": (-0.80, -2.00, 1.45), "target": (0.20, -0.30, 0.20), "lens": 33.0}]}},
]


def build(radius: float = 0.0045, n_ducks: int = 3, release: bool = True) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=max(16, round(16 * 0.0045 / radius)),  # finer particles: smaller steps (motion < r per substep)
        iterations=2,
        domain_min=(-2.4, -2.4, -0.02),
        domain_max=(2.4, 2.4, 2.0),
        # The water wets the deck: the deck adds the density missing behind it, pulls the water with
        # the adhesion (which the ducks get too, as with cohesion before the two were split) and holds
        # it with more friction. A spill then stays one puddle; without, a film one or two particles
        # thick tears into a lace of rivulets (1.7 l at r = 1.5 mm: 0.9 m across with 17 cm2 of holes,
        # against 4.8 m across with 2.4 m2 of holes; without the adhesion or the friction it still tears).
        fluid_wall_density=True,
        fluid_adhesion=0.15,
        fluid_wall_friction=0.3,
        fluid_cohesion=0.15,
        xsph=48.0,
        settle_time=0.7,     # the pre-roll: the hammock comes to rest before the first shot
        settle_damping=6.0,
    )
    sc = Scene(prm, name="backyard")
    d = 2.0 * radius

    size = 1.2
    n = int(round(size / d))
    verts, tris, corners = grid_cloth(size, size, n, n, origin=(-size / 2, -size / 2, POST_HEIGHT),
                                      axis_u=(1, 0, 0), axis_v=(0, 1, 0))
    c0 = verts[corners].copy()
    c1 = c0 * np.array([CORNER_PULL, CORNER_PULL, 1.0])

    def pins(t, c0=c0, c1=c1):
        a = smoothstep(t / 0.5)
        return (1 - a) * c0 + a * c1

    sc.add_cloth(Cloth(verts, tris, areal_density=0.35, stretch_compliance=2e-4, bend_compliance=1.0,
                       pinned=corners, long_range_slack=0.08, pin_motion=pins, name="canvas"))
    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="deck", friction=0.4))
    if release:
        sc.at(RELEASE_TIME, lambda world: world.release_pins(0, [FRONT_RIGHT]))

    can = WateringCan()
    pour = Emitter(radius=CAN_SCALE * SPOUT_RADIUS, motion=can.spout, start=0.0, stop=TILT_OUT[1])
    sc.add_emitter(pour, capacity=2 * pour.count(d))  # room for a second pour in the live viewer

    rng = np.random.default_rng(7)
    drops = [(0.02, -0.06, 1.75, 2.4), (0.13, 0.08, 1.8, 3.1), (-0.1, -0.12, 1.85, 3.8)]
    for k, (x, y, z, t) in enumerate(drops[:n_ducks]):
        R = rotation_matrix((0, 0, 1), float(rng.uniform(0, 360))) @ rotation_matrix((1, 0, 0), float(rng.uniform(-20, 20)))
        sc.add_rigid(rigid_from_model(DUCK, size=0.11, spacing=d, density=250, position=(x, y, z),
                                      rotation=R, name=f"duck{k}", release_time=t, root=ROOT))

    sc.render = garden(
        preview_camera={"pos": (-0.4, -2.5, 1.05), "look": (0.1, 0.0, 0.5)},
        camera={"location": (-0.4, -2.5, 1.05), "target": (0.1, 0.0, 0.5), "lens": 38.0, "fstop": 4.0},
        camera_keys=[  # slow push-in while the hammock fills, then follow the cascade down
            {"frame": 0, "location": (-0.55, -3.0, 1.3), "target": (0.05, 0.05, 0.6), "lens": 34.0},
            {"frame": 380, "location": (-0.4, -2.5, 1.05), "target": (0.1, 0.0, 0.5), "lens": 38.0},
            {"frame": 430, "location": (-0.2, -2.35, 0.9), "target": (0.25, -0.15, 0.35), "lens": 38.0},
            {"frame": 600, "location": (0.0, -2.5, 0.95), "target": (0.3, -0.2, 0.25), "lens": 36.0},
        ],
        shots=SHOTS,
        audio={"materials": {"duck": "rubber"}},
        posts=[[float(x), float(y), POST_HEIGHT] for x, y, _ in c1],
        rigging={"offset": 0.08, "rope": 0.0055, "ring": 0.022},
        props=[{"path": str(CAN.relative_to(ROOT)), "matrix": can.matrix(0.0).tolist(), "remove": ROSE,
                "keys": [{"time": round(float(t), 4), "matrix": np.round(can.matrix(t), 5).tolist()}
                         for t in np.arange(TILT_IN[0], TILT_OUT[1] + 1e-6, 1.0 / prm.fps)]}, *DRESSING],
    )
    return sc
