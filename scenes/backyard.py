"""Hero scene "backyard": a watering can fills a hammock, rubber ducks drop in, a rope slips.

Time line (seconds)
  0.0 - 0.8   the four posts pull the canvas corners inwards: the flat sheet droops into a hammock
  0.8 - 5.6   the watering can pours; the water's weight stretches the canvas      (fluid <-> cloth)
  2.4, 3.1, 3.8   rubber ducks are dropped in, splash and float                    (rigid <-> fluid)
  6.6         the front-right corner slips off its post: the hammock tips, the water cascades
              over the edge onto the deck and washes the ducks out                (rigid <-> cloth)
"""

from pathlib import Path

import numpy as np

from acgsim.geometry.shapes import grid_cloth, rigid_from_model, rotation_matrix
from acgsim.scene import PLANE, Cloth, Collider, Emitter, Scene, SimParams
from scenes.looks import garden

ROOT = Path(__file__).resolve().parents[1]
CAN = ROOT / "assets/models/watering_can_metal_01/watering_can_metal_01.gltf"
DUCK = ROOT / "assets/models/rubber_duck_toy/rubber_duck_toy.gltf"

POST_HEIGHT = 0.85
CORNER_PULL = 0.85        # corners end at this fraction of the flat sheet's half size
RELEASE_TIME = 6.6        # the front-right corner slips off its post
FRONT_RIGHT = 1           # index into the corner list of grid_cloth: (+x, -y)

# The clip (make_video.py --shots): 60 frames per second, so every second frame played at 30 fps is
# real time and every frame 2x slow motion. Ducks land at ~2.9, 3.6 and 4.3 s, the corner slips at 6.6 s.
SHOTS = [
    {"name": "opening", "frames": "0:160:2", "transition": "cut",  # the sheet droops, the can starts pouring
     "camera": {"mode": "keys", "keys": [
         {"frame": 0, "location": (-0.55, -2.90, 1.30), "target": (0.0, 0.0, 0.60), "lens": 40.0},
         {"frame": 160, "location": (-0.42, -2.45, 1.12), "target": (0.0, 0.0, 0.55), "lens": 45.0}]}},
    {"name": "ducks", "frames": "160:272:1", "transition": "cut",  # 2x: three ducks splash into the hammock
     "camera": {"mode": "static", "location": (-0.50, -1.30, 1.05), "target": (0.0, 0.0, 0.45), "lens": 50.0,
                "fstop": 4.0}},
    {"name": "pour", "frames": "272:340:1", "transition": "cut",  # 2x: side-on to the stream where it lands,
     "camera": {"mode": "static", "location": (0.43, -0.64, 0.95), "target": (-0.40, -0.08, 0.60), "lens": 42.0,
                "fstop": 4.0}},                                     # high enough to see over the front edge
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


def build(radius: float = 0.0045, pour_start: float = 0.8, pour_stop: float = 5.6, n_ducks: int = 3,
          release: bool = True) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=max(16, round(16 * 0.0045 / radius)),  # finer particles: smaller steps (motion < r per substep)
        iterations=2,
        domain_min=(-2.4, -2.4, -0.02),
        domain_max=(2.4, 2.4, 2.0),
        fluid_wall_friction=0.08,
        fluid_cohesion=0.15,
        xsph=48.0,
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
        a = min(max(t / 0.8, 0.0), 1.0)
        a = a * a * (3 - 2 * a)  # smoothstep
        return (1 - a) * c0 + a * c1

    sc.add_cloth(Cloth(verts, tris, areal_density=0.35, stretch_compliance=2e-4, bend_compliance=1.0,
                       pinned=corners, long_range_slack=0.08, pin_motion=pins, name="canvas"))
    sc.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="deck", friction=0.4))
    if release:
        sc.at(RELEASE_TIME, lambda world: world.release_pins(0, [FRONT_RIGHT]))

    # Watering can held above the back-left of the hammock; its rose is the emitter.
    tilt = rotation_matrix((0, 0, 1), -35.0) @ rotation_matrix((1, 0, 0), 62.0)
    scale = 1.3
    rose_model = np.array([0.0, -0.275, 0.154])      # rose centre (z-up model coordinates)
    spout_model = np.array([0.0, -0.788, 0.616])     # spout axis, pointing out of the rose
    rose_world = np.array([-0.2, 0.2, 1.12])
    M = np.eye(4)
    M[:3, :3] = tilt * scale
    M[:3, 3] = rose_world - tilt @ (scale * rose_model)
    direction = tilt @ spout_model
    sc.add_emitter(Emitter(center=tuple(rose_world + 0.012 * direction), direction=tuple(direction),
                           radius=0.028, speed=1.5, start=pour_start, stop=pour_stop, spread_deg=4.0),
                   capacity=round(40_000 * (0.0045 / radius) ** 3))  # ~1.8 pours: room to pour more live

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
        posts=[[float(x), float(y), POST_HEIGHT] for x, y, _ in c1],
        props=[{"path": str(CAN.relative_to(ROOT)), "matrix": M.tolist()}],
    )
    return sc
