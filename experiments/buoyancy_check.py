"""How deep the floating bodies of scenes/buoyancy.py sit, against Archimedes.

A body lighter than water floats with the share of its volume below the waterline equal to its
density over water's. Here every body particle stands for a cube of the lattice, so the share of a
body's particles below the water level is its submerged share. The level is that of the water away
from the bodies (the top particles' centres plus one radius: where the lattice's cells end).

    python experiments/buoyancy_check.py out/r7/buoyancy [--frame 479]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim.export import frame_files, load_frame  # noqa: E402


def water_level(fluid, bodies, radius, cell=0.02, clearance=0.12):
    """Height of the free surface away from the bodies: median over columns of the top particle."""
    xy = np.floor(fluid[:, :2] / cell).astype(np.int64)
    key = xy[:, 0] * 100003 + xy[:, 1]
    order = np.lexsort((fluid[:, 2], key))
    last = np.r_[key[order][1:] != key[order][:-1], True]
    tops = fluid[order][last]
    far = np.all(np.linalg.norm(tops[:, None, :2] - bodies[None, :, :2], axis=2) > clearance, axis=1)
    return float(np.median(tops[far, 2])) + radius


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sim")
    ap.add_argument("--frame", type=int, default=None, help="default: the last exported frame")
    args = ap.parse_args()
    meta = json.loads((Path(args.sim) / "scene.json").read_text())
    files = frame_files(args.sim)
    f = args.frame if args.frame is not None else max(files)
    fr = load_frame(files[f])
    rho_w = 1000.0
    level = water_level(fr["fluid_x"], fr["rigid_com"], meta["radius"])
    print(f"frame {f} (t = {float(fr['time']):.2f} s): water level {level:.4f} m")
    print(f"{'body':14s} {'density':>8s} {'expected':>9s} {'measured':>9s}")
    for k, body in enumerate(meta["rigids"]):
        x = np.asarray(body["points"]) @ np.asarray(fr["rigid_R"][k]).T + np.asarray(fr["rigid_com"][k])
        share = float(np.mean(x[:, 2] < level))
        expected = body["density"] / rho_w
        note = f"{expected:9.2f}" if expected < 1 else "    sinks"
        print(f"{body['name']:14s} {body['density']:8.0f} {note} {share:9.2f}")


if __name__ == "__main__":
    main()
