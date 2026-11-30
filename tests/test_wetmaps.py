"""Wet maps (render/wetmaps.py) on hand-made water.

Run:  .venv/bin/python tests/test_wetmaps.py [arch]

1. a puddle on the deck wets the texels under it, with the first and the last time it was there;
   the rest of the deck stays dry
2. water against the inside of the tub wets the map at its angle and height; water against the
   outside of the wall wets nothing (only the inner face is mapped)
3. bodies: wetness rises at once and dries exponentially
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "render"))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")
from wetmaps import WetMaps, body_wetness, plan_maps  # noqa: E402

R_P = 0.002
META = {"radius": R_P, "domain": {"min": [-0.5, -0.5, -0.02], "max": [0.5, 0.5, 0.6]}, "rigids": [],
        "colliders": [{"name": "deck", "kind": 0, "a": [0, 0, 0], "b": [0, 0, 1], "friction": 0.4, "thickness": 0.03},
                      {"name": "tub", "kind": 2, "a": [0.2, 0.1, 0.03], "b": [0.1, 0.12, 0.2], "friction": 0.5,
                       "thickness": 0.02}]}


def disc(center, radius, z):
    g = np.arange(-radius, radius, R_P)
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    keep = np.hypot(x, y) < radius
    return np.stack([x[keep] + center[0], y[keep] + center[1], np.full(keep.sum(), z)], 1).astype(np.float32)


def test_deck():
    maps = plan_maps(META)
    wm = WetMaps(META, 100_000, maps)
    puddle = disc((-0.2, -0.2), 0.03, R_P)
    wm.add(puddle, 1.0)
    wm.add(puddle, 2.5)
    wm.add(disc((-0.2, -0.2), 0.03, 0.2), 3.0)   # in the air above it: no contact
    res = wm.result()
    first, last = res["deck_first"], res["deck_last"]
    m = maps[0]
    a = int((-0.2 - m["origin"][0]) / m["texel"])
    b = int((-0.2 - m["origin"][1]) / m["texel"])
    wet = np.isfinite(first)
    area = wet.sum() * m["texel"] ** 2
    print(f"puddle: centre texel first {first[a, b]:.1f} s, last {last[a, b]:.1f} s; wet area {area * 1e4:.1f} cm^2 "
          f"(disc {math.pi * 0.03 ** 2 * 1e4:.1f} cm^2)")
    assert first[a, b] == 1.0 and last[a, b] == 2.5
    assert math.pi * 0.03 ** 2 < area < 1.6 * math.pi * 0.03 ** 2, "the wet area should be the puddle's (plus a rim)"
    assert not wet[: a - 20].any(), "dry deck got wet"


def test_tub():
    maps = plan_maps(META)
    tub = next(m for m in maps if m["name"] == "tub")
    wm = WetMaps(META, 1000, maps)
    (cx, cy, z0), (r0, r1, h) = META["colliders"][1]["a"], META["colliders"][1]["b"]
    z = z0 + 0.1
    wall = r0 + (r1 - r0) * 0.1 / h
    theta = 0.7
    inside = np.array([[cx + (wall - 1.5 * R_P) * math.cos(theta), cy + (wall - 1.5 * R_P) * math.sin(theta), z]],
                      np.float32)
    outside = np.array([[cx + (wall + 0.02 + 1.5 * R_P) * math.cos(-2.0), cy + (wall + 0.02 + 1.5 * R_P) * math.sin(-2.0),
                         z]], np.float32)
    wm.add(np.concatenate([inside, outside]), 0.5)
    first = wm.result()["tub_first"]
    wet = np.argwhere(np.isfinite(first))
    a = int((theta + math.pi) / (2 * math.pi) * first.shape[0])
    b = int(0.1 / tub["texel"])
    print(f"tub: wet texels {len(wet)}, around ({wet[:, 0].mean():.0f}, {wet[:, 1].mean():.0f}), expected ({a}, {b})")
    assert len(wet) == 9 and abs(wet[:, 0].mean() - a) <= 1 and abs(wet[:, 1].mean() - b) <= 1, \
        "only the inside of the wall, at the water's angle and height"


def test_bodies():
    times = np.array([0.0, 0.1, 0.2, 1.2, 2.2])
    contact = np.array([[0.0], [0.5], [0.0], [0.0], [0.0]])
    w = body_wetness(contact, times, dry_time=1.0, gain=4.0)[:, 0]
    print("body wetness:", np.round(w, 3).tolist())
    assert w[0] == 0 and w[1] == 1.0 and abs(w[2] - math.exp(-0.1)) < 1e-9 and abs(w[4] - math.exp(-2.1)) < 1e-9


if __name__ == "__main__":
    test_deck()
    test_tub()
    test_bodies()
    print("ok")
