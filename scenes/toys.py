"""Shared pieces of the two toy scenes on the wooden floor (scenes/knockdown.py, scenes/drape.py).

Not a scene itself: the painted blocks and their pyramid, and the floor they stand on.
"""

import numpy as np

from acgsim.geometry.shapes import box_rigid, rotation_matrix
from acgsim.scene import PLANE, Collider

BLOCK = 0.04                      # m, half the edge of a block
# Lacquered toy blocks in the colours of the backyard's hammock, and one of bare wood: (colour, how
# much of the wood's grain shows through the paint).
PAINT = [((0.62, 0.07, 0.04), 0.35), ((0.03, 0.30, 0.34), 0.35), ((0.80, 0.47, 0.05), 0.35),
         ((0.82, 0.74, 0.58), 0.35), ((0.95, 0.78, 0.52), 0.6)]
LACQUER = {"Coat Weight": 0.3, "Coat Roughness": 0.15}


def painted(k: int) -> dict:
    """Render material of block number k: painted wood with a small bevel (acgsim.scene.RigidBody.material)."""
    color, grain = PAINT[k % len(PAINT)]
    return {"color": color, "texture": "wood_floor_deck", "grain": grain, "uv_scale": 0.7, "bevel": 0.003,
            "roughness": 0.42, "inputs": dict(LACQUER)}


def rubber(color) -> dict:
    """A glossy rubber ball."""
    return {"color": color, "roughness": 0.3, "inputs": {"Coat Weight": 0.5, "Coat Roughness": 0.1}}


def floor(scene, friction: float = 0.5):
    return scene.add_collider(Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="floor", friction=friction))


def on_floor(body, height):
    """Stand a body with its lowest particle `height` above the floor."""
    R = np.asarray(body.rotation, float)
    lowest = (body.local_points @ R.T)[:, 2].min()
    body.position = (body.position[0], body.position[1], height - lowest)
    return body


def pyramid(scene, layers: int, seed: int) -> float:
    """A square pyramid of blocks at the origin, `layers` along the edge of its base (3: 9 + 4 + 1),
    each block turned a few degrees. Returns the height at which a body on top rests."""
    radius = scene.params.radius
    d = 2.0 * radius
    rng = np.random.default_rng(seed)
    pitch = 2.0 * BLOCK + 0.5 * d  # blocks of a layer stand a little apart
    z = 1.25 * radius              # a resting particle's height above the floor
    for layer in range(layers):
        n = layers - layer
        for i in range(n):
            for j in range(n):
                block = box_rigid((BLOCK, BLOCK, BLOCK), d, density=500,
                                  position=((i - (n - 1) / 2) * pitch, (j - (n - 1) / 2) * pitch, 0.0),
                                  rotation=rotation_matrix((0, 0, 1), float(rng.uniform(-4.0, 4.0))),
                                  name=f"block{layer}_{i}{j}")
                block.material = painted(2 * layer + i + 2 * j)
                scene.add_rigid(on_floor(block, z))
        z += 2.0 * BLOCK + 0.25 * radius
    return z
