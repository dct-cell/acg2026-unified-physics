"""Whitewater (render/whitewater.py): where diffuse particles appear and how they move.

Run:  .venv/bin/python tests/test_whitewater.py [arch]

1. still water and a ball of water in free fall emit nothing (whitewater needs motion relative to
   the surrounding water); two slabs of water colliding head-on do, and the same twice over (up to
   the summation order of GPU atomics)
2. a bubble in still water rises at the configured speed; a spray droplet in air falls with g
3. what the sound needs: every new particle is counted as born, and spray that comes down is
   recorded once, on a solid (the deck) or on water, with its speed
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "render"))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")
from acgsim.physics.colliders import ColliderShapes  # noqa: E402
from acgsim.scene import PLANE  # noqa: E402
from whitewater import BUBBLE, SPRAY, Whitewater  # noqa: E402

R_P = 0.002
D = 2 * R_P
DOMAIN = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))


def block(lo, hi):
    axes = [np.arange(a, b, D) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)


def run(x, v, frames=8, dt=1.0 / 480, gravity=(0.0, 0.0, -9.81), **params):
    ww = Whitewater(R_P, len(x) + 16, None, DOMAIN, gravity=gravity, **params)
    ids = np.arange(len(x), dtype=np.int32)
    out = None
    for f in range(frames):
        out = ww.step(x + v * f * dt, v, ids, f, dt if f else 0.0)
    return out


def test_emission():
    rng = np.random.default_rng(1)
    water = block((-0.06, -0.06, -0.06), (0.06, 0.06, 0.06))
    still = rng.normal(0.0, 0.01, water.shape).astype(np.float32)          # solver noise, ~1 cm/s
    falling = still + np.array([0.0, 0.0, -3.0], np.float32)               # a ball of water falling at 3 m/s
    left = block((-0.10, -0.05, -0.05), (-0.002, 0.05, 0.05))
    right = block((0.002, -0.05, -0.05), (0.10, 0.05, 0.05))
    slabs = np.concatenate([left, right])
    clash = np.concatenate([np.tile([2.0, 0.0, 0.0], (len(left), 1)),
                            np.tile([-2.0, 0.0, 0.0], (len(right), 1))]).astype(np.float32)
    counts = {}
    for label, x, v in (("still water", water, still), ("falling ball", water, falling), ("colliding slabs", slabs, clash)):
        d = run(x, v)
        counts[label] = len(d["x"])
        print(f"{label:16s}: {len(d['x']):6d} diffuse particles, kinds {np.bincount(d['kind'], minlength=3)}")
    assert counts["still water"] == 0 and counts["falling ball"] == 0, "whitewater without relative motion"
    assert counts["colliding slabs"] > 100, "colliding water made no whitewater"
    # the same twice: emission is hashed, so only the summation order of GPU atomics may differ
    from scipy.spatial import cKDTree

    a, b = run(slabs, clash), run(slabs, clash)
    assert np.array_equal(np.bincount(a["kind"], minlength=3), np.bincount(b["kind"], minlength=3)), "kinds differ"
    gap = cKDTree(b["x"]).query(a["x"])[0].max()
    print(f"second run: same counts, positions within {gap * 1000:.4f} mm")
    assert gap < 1e-4, "two runs differ"
    print("emission ok")


def test_motion():
    water = block((-0.1, -0.1, -0.2), (0.1, 0.1, 0.1))
    ww = Whitewater(R_P, len(water) + 16, None, DOMAIN, bubble_rise=0.15, lifetime=(5.0, 5.0))
    ids = np.arange(len(water), dtype=np.int32)
    zero = np.zeros_like(water)
    ww.step(water, zero, ids, 0, 0.0)
    c = ww.cur  # put a bubble in the middle of the water and a droplet above it
    ww.n_diffuse[None] = 2
    for k, (pos, kind) in enumerate((((0.0, 0.0, -0.05), BUBBLE), ((0.0, 0.0, 0.5), SPRAY))):
        ww.dx[c][k] = pos
        ww.dv[c][k] = (0.0, 0.0, 0.0)
        ww.dkind[c][k] = kind
        ww.dlife[c][k] = 5.0
        ww.dsize[c][k] = 0.001
    dt = 1.0 / 480
    for f in range(1, 49):  # 0.1 s
        d = ww.step(water, zero, ids, f, dt)
    bubble = d["x"][d["kind"] == BUBBLE][0]
    spray = d["x"][d["kind"] == SPRAY][0]
    rise = (bubble[2] + 0.05) / 0.1
    fall = 0.5 - spray[2]
    print(f"bubble rose {rise:.3f} m/s (configured 0.15); droplet fell {fall * 1000:.1f} mm in 0.1 s "
          f"(free fall {0.5 * 9.81 * 0.01 * 1000:.1f} mm)")
    assert 0.12 < rise < 0.16, "bubble rise speed"
    assert 0.9 * 0.049 < fall < 0.0491, "spray must fall almost freely"
    print("motion ok")


def test_events():
    left = block((-0.10, -0.05, -0.05), (-0.002, 0.05, 0.05))
    right = block((0.002, -0.05, -0.05), (0.10, 0.05, 0.05))
    slabs = np.concatenate([left, right])
    clash = np.concatenate([np.tile([2.0, 0.0, 0.0], (len(left), 1)),
                            np.tile([-2.0, 0.0, 0.0], (len(right), 1))]).astype(np.float32)
    ww = Whitewater(R_P, len(slabs) + 16, None, DOMAIN, lifetime=(5.0, 5.0))
    ids = np.arange(len(slabs), dtype=np.int32)
    born = 0
    for f in range(8):
        d = ww.step(slabs + clash * f / 480, clash, ids, f, 1.0 / 480 if f else 0.0)
        born += int(d["born"])
    print(f"born {born} = alive {len(d['x'])}")
    assert born == len(d["x"]) > 100, "births must add up to the particles alive"

    deck = ColliderShapes.from_metadata([{"name": "deck", "kind": PLANE, "a": (0, 0, 0), "b": (0, 0, 1)}])
    pool = block((0.3, -0.1, 0.0), (0.5, 0.1, 0.05))  # still water beside the drop that hits the deck
    ww = Whitewater(R_P, len(pool) + 16, deck, DOMAIN, lifetime=(5.0, 5.0))
    pid = np.arange(len(pool), dtype=np.int32)
    zero = np.zeros_like(pool)
    ww.step(pool, zero, pid, 0, 0.0)
    c = ww.cur
    ww.n_diffuse[None] = 2  # one drop above the deck, one above the pool
    for k, pos in enumerate(((0.0, 0.0, 0.05), (0.4, 0.0, 0.25))):
        ww.dx[c][k] = pos
        ww.dv[c][k] = (0.0, 0.0, 0.0)
        ww.dkind[c][k] = SPRAY
        ww.dlife[c][k] = 5.0
        ww.dsize[c][k] = 0.001
    drops = []
    for f in range(1, 145):  # 0.3 s
        d = ww.step(pool, zero, pid, f, 1.0 / 480)
        drops += [(f, *x, s, solid) for x, s, solid in zip(d["drops_x"], d["drops_speed"], d["drops_solid"])]
    print("drops:", [(f, round(float(z), 3), round(float(s), 2), int(solid)) for f, x, y, z, s, solid in drops])
    assert len(drops) == 2, "each drop must be recorded once"
    solid = [dr for dr in drops if dr[5] == 1][0]
    water = [dr for dr in drops if dr[5] == 0][0]
    v_deck = np.sqrt(2 * 9.81 * 0.05)  # free fall from 5 cm (air drag is tiny)
    assert abs(solid[4] - v_deck) < 0.1 and abs(solid[3]) < 0.01, "deck landing"
    assert water[4] > 1.0 and 0.0 < water[3] < 0.08, "the other drop comes down into the pool"
    print("events ok")


if __name__ == "__main__":
    test_emission()
    test_motion()
    test_events()
