"""Morning floor: a ball knocks down a pyramid of blocks (rigid <-> rigid, no water).

Painted wooden blocks are stacked into a square pyramid on a wooden floor, with a rubber duck on top
and one beside it. A heavy ball is thrown at it. Nothing is scripted after the throw: the ball loses its
momentum to the blocks it hits, those push their neighbours and the layer above, and the pile slides
apart over the floor; the ball itself is deflected and slowed. All of it comes from particle contacts
with friction between the bodies (physics/contact.py) and shape matching (physics/rigid.py).
"""

from acgsim.geometry.shapes import icosphere, rigid_from_mesh, rigid_from_model, rotation_matrix
from acgsim.scene import Scene, SimParams
from scenes.looks import morning
from scenes.studio import DUCK, MATERIALS, ROOT, substeps
from scenes.toys import BLOCK, floor, on_floor, pyramid, rubber

BALL = 0.06                       # m, the ball's radius
THROW = 0.6                       # s, when the ball is let go
START = (-1.15, 0.0, 0.16)        # where it is held until then, left of the frame
# Three quarters from the front right, low; the replay looks along the floor from closer in.
CAMERA = {"location": (0.82, -1.32, 0.52), "target": (0.10, 0.0, 0.13), "lens": 38.0, "fstop": 5.6}
CLOSE = {"location": (0.58, -0.98, 0.2), "target": (0.02, 0.0, 0.13), "lens": 40.0, "fstop": 4.0}
# name: from, to (seconds), how many times slower than real time, camera. The hit itself is over in
# a quarter of a second, so it is shown twice: the whole throw at half speed, then the hit alone.
SECONDS = {"throw": (0.5, 2.5, 2.0, CAMERA), "replay": (0.72, 1.17, 8.0, CLOSE)}


def shots(fps):
    """The shot list at this frame rate; a shot cannot be played slower than its frames allow."""
    out = []
    for name, (a, b, slow, camera) in SECONDS.items():
        step = max(1, round(fps / (30.0 * slow)))
        out.append({"name": name, "frames": f"{round(a * fps)}:{round(b * fps)}:{step}",
                    "transition": "cut", "camera": {"mode": "static", **camera}})
    return out


def build(radius: float = 0.002, fps: int = 240, layers: int = 3, speed: float = 4.5,
          ball_density: float = 1100.0, aim: float = 0.12, seed: int = 3) -> Scene:
    """layers: blocks along the edge of the pyramid's base (3: 9 + 4 + 1 blocks). speed (m/s) and
    ball_density (kg/m^3) set what the ball brings; aim is the height (m) at which it meets the pile."""
    prm = SimParams(
        radius=radius,
        fps=fps,
        substeps=substeps(radius, speed=max(6.0, 1.3 * speed), fps=fps),
        iterations=3,
        domain_min=(-1.6, -1.4, -0.05),
        domain_max=(1.8, 1.4, 1.6),
        settle_time=0.4,          # the pile comes to rest before the first shot
        settle_damping=6.0,
    )
    sc = Scene(prm, name="knockdown")
    d = 2.0 * radius
    floor(sc)
    gap = 1.25 * radius           # a resting particle's height above the floor
    pitch = 2.0 * BLOCK + 0.5 * d
    z = pyramid(sc, layers, seed)
    top = rigid_from_model(DUCK, size=0.1, spacing=d, density=250, position=(0.0, 0.0, 0.0),
                           rotation=rotation_matrix((0, 0, 1), 200.0), name="duck_top", root=ROOT)
    sc.add_rigid(on_floor(top, z))
    side = rigid_from_model(DUCK, size=0.1, spacing=d, density=250, position=(0.3, -0.24, 0.0),
                            rotation=rotation_matrix((0, 0, 1), 140.0), name="duck_side", root=ROOT)
    sc.add_rigid(on_floor(side, gap))

    # The throw: a shallow arc that meets the pile at height `aim` (ballistic, from START).
    reach = -START[0] - (layers * pitch / 2 + BALL)
    flight = reach / speed
    up = (aim - START[2] + 0.5 * 9.81 * flight ** 2) / flight
    v, f = icosphere(BALL, 3)
    ball = rigid_from_mesh(v, f, d, ball_density, START, velocity=(speed, 0.0, up),
                           angular_velocity=(0.0, speed / BALL * 0.5, 0.0), name="ball")
    ball.material = rubber((0.62, 0.03, 0.03)) if ball_density < 3000 else MATERIALS["steel"]
    ball.release_time = THROW
    sc.add_rigid(ball)

    sc.render = morning(
        preview_camera={"pos": CAMERA["location"], "look": CAMERA["target"]},
        camera=CAMERA,
        shots=shots(fps),
    )
    return sc
