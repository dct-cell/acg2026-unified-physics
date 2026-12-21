"""What simulations of scenes/wave.py did, in numbers that can be held against a dam-break experiment:
when the front reached the far wall, and how high the water climbed there.

    python experiments/wave_check.py out/oral-water/wave_i [more simulations ...]

For the 0.6 x 0.4 m column in the 1.2 m tank, Martin and Moyce (1952) give an arrival after about
0.41 s. A front at 2 sqrt(g H), turned upwards by the wall, would rise 2 H: water that climbs much
higher than that was thrown up by a fluid that gave way under the impact (see scenes/wave.py).
"""

import json
import sys
from pathlib import Path

import numpy as np


def check(sim):
    sim = Path(sim)
    meta = json.loads((sim / "scene.json").read_text())
    build, prm = meta["build"], meta["params"]
    tank = next(c for c in meta["colliders"] if c["name"] == "tank")
    wall = tank["a"][0] + tank["b"][0]                   # x of the far wall
    height = build["height"]
    arrival, top, bulk = None, 0.0, 0.0
    for path in sorted((sim / "frames").glob("*.npz")):
        frame = np.load(path)
        x, t = frame["fluid_x"], float(frame["time"])
        if arrival is None and np.percentile(x[:, 0], 99.9) > wall - 0.02:
            arrival = t
        near = x[x[:, 0] > wall - 0.15, 2]               # the last 15 cm before the wall
        if len(near):
            top, bulk = max(top, float(near.max())), max(bulk, float(np.percentile(near, 99.0)))
    return (f"{sim.name:10s} {len(x):8d} particles, {prm['substeps']:2d} substeps x {prm['iterations']} iterations: "
            f"front at the far wall after {arrival if arrival is not None else float('nan'):.2f} s, "
            f"climbs to {top:.2f} m = {top / height:.2f} column heights "
            f"(99% of the water at the wall below {bulk:.2f} m = {bulk / height:.2f})")


if __name__ == "__main__":
    for sim in sys.argv[1:]:
        print(check(sim), flush=True)
