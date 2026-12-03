"""Studio: bodies of different densities dropped into water (rigid <-> fluid, rigid <-> rigid).

Eight bodies from 120 to 7800 kg/m^3 fall one after another into a glass tank of water. Those
lighter than water float with the share of their volume below the waterline that equals their
density relative to water's (Archimedes): the foam ball barely dips in, the ice cube floats almost
submerged; the plastic ball, the brick and the steel cube sink. Buoyancy is not scripted: it follows
from the density constraint and the mass ratios of the two-way coupling (experiments/buoyancy_check.py
measures it). Until they are let go the bodies are held above the frame.
"""

from acgsim.geometry.shapes import box_rigid, icosphere, rigid_from_mesh, rigid_from_model, rotation_matrix
from acgsim.scene import Scene, SimParams
from scenes.looks import studio
from scenes.studio import DUCK, MATERIALS, ROOT, STUDIO_WATER, substeps, tank

HALF = (0.5, 0.3, 0.35)           # the tank's inside: 1.0 x 0.6 m, 0.7 m high
DEPTH = 0.25
HOLD = 1.0                        # m: where the bodies wait, above the frame
# name, shape and size (m: sphere radius, box half extents, duck's largest extent), density
# (kg/m^3), material, (x, y), tilt (degrees about x, y), release (s)
BODIES = [
    ("duck",         "duck",   0.12,                   250,  None,      (-0.30, 0.08),  (0, 0),   0.5),
    ("pine_block",   "box",    (0.06, 0.045, 0.035),   500,  "pine",    (0.06, -0.10),  (10, 25), 0.95),
    ("foam_ball",    "sphere", 0.05,                   120,  "foam",    (0.32, 0.12),   (0, 0),   1.4),
    ("ice_cube",     "box",    (0.035, 0.035, 0.035),  917,  "ice",     (-0.08, 0.13),  (20, 35), 1.85),
    ("plank",        "box",    (0.12, 0.03, 0.0125),   450,  "pine",    (-0.34, -0.14), (5, -15), 2.3),
    ("plastic_ball", "sphere", 0.045,                  1100, "plastic", (0.20, -0.02),  (0, 0),   2.75),
    ("brick",        "box",    (0.06, 0.03, 0.02),     1900, "brick",   (0.38, -0.15),  (15, 40), 3.2),
    ("steel_cube",   "box",    (0.025, 0.025, 0.025),  7800, "steel",   (-0.12, -0.04), (30, 20), 3.65),
]

# From the front, a little above the rim, while they fall; then down to the waterline, where the
# front glass shows how deep each floating body sits (60 fps sim, step 2: real time at 30 fps)
_CAMERA = {
    "mode": "keys",
    "fstop": 5.6,
    "keys": [
        {"frame": 0, "location": (0.0, -1.5, 0.74), "target": (0.0, 0.0, 0.25), "lens": 34.0},
        {"frame": 300, "location": (0.0, -1.5, 0.74), "target": (0.0, 0.0, 0.25), "lens": 34.0},
        {"frame": 400, "location": (0.04, -1.6, 0.27), "target": (0.0, 0.0, 0.25), "lens": 38.0},
    ],
}
SHOTS = [
    {"name": "drops", "frames": "24:300:2", "transition": "cut", "camera": _CAMERA},
    {"name": "waterline", "frames": "300:480:2", "transition": "cut", "camera": _CAMERA},
]


def body(name, shape, size, density, d):
    if shape == "duck":
        return rigid_from_model(DUCK, size=size, spacing=d, density=density, position=(0, 0, 0), name=name,
                                root=ROOT)
    if shape == "sphere":
        v, f = icosphere(size, 3)
        return rigid_from_mesh(v, f, d, density, (0, 0, 0), name=name)
    return box_rigid(size, d, density, (0, 0, 0), name=name)


def build(radius: float = 0.0025) -> Scene:
    prm = SimParams(
        radius=radius,
        fps=60,
        substeps=substeps(radius),
        iterations=3,
        domain_min=(-0.52, -0.32, -0.05),
        domain_max=(0.52, 0.32, 1.2),
        **STUDIO_WATER,
        settle_time=0.3,     # the water at rest before the first body drops
        settle_damping=6.0,
    )
    sc = Scene(prm, name="buoyancy")
    d = 2.0 * radius
    hx, hy, _ = HALF
    sc.add_collider(tank(HALF))
    sc.add_fluid_box((-hx, -hy, 0.0), (hx, hy, DEPTH))
    for name, shape, size, density, material, (x, y), (ax, ay), t in BODIES:
        b = body(name, shape, size, density, d)
        b.position = (x, y, HOLD)
        b.rotation = rotation_matrix((0, 1, 0), ay) @ rotation_matrix((1, 0, 0), ax)
        b.release_time = t
        if material:
            b.material = MATERIALS[material]
        sc.add_rigid(b)

    first = _CAMERA["keys"][0]
    sc.render = studio(
        preview_camera={"pos": first["location"], "look": first["target"]},
        camera={"location": first["location"], "target": first["target"], "lens": first["lens"],
                "fstop": _CAMERA["fstop"]},
        camera_keys=_CAMERA["keys"],
        shots=SHOTS,
        surface={"ghosts": ["tank"]},
    )
    return sc
