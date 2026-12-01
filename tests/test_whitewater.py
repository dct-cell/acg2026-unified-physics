"""Whitewater (render/whitewater.py): where diffuse particles appear and how they move.

Run:  .venv/bin/python tests/test_whitewater.py [arch]

1. still water with solver noise, gentle sloshing and a ball of water in free fall emit nothing
   (whitewater needs violent motion relative to the surrounding water), nor does water just poured
   out of a nozzle; two slabs of water colliding head-on do, and the same twice over (up to the
   summation order of GPU atomics)
2. a bubble in still water rises at the configured speed, but not in water falling freely with it; a
   spray droplet in air falls with g; foam dissolves over its lifetime, spray and bubbles do not
3. what the sound needs: every new particle is counted as born, and spray that comes down is
   recorded once, on a solid (the deck or the cloth) or on water, with its speed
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
from whitewater import BUBBLE, FOAM, SPRAY, Whitewater  # noqa: E402

R_P = 0.002
D = 2 * R_P
DOMAIN = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))


def block(lo, hi):
    axes = [np.arange(a, b, D) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)


def slabs():
    """Two slabs of water colliding head-on at 2 m/s each."""
    left = block((-0.10, -0.05, -0.05), (-0.002, 0.05, 0.05))
    right = block((0.002, -0.05, -0.05), (0.10, 0.05, 0.05))
    v = np.concatenate([np.tile([2.0, 0.0, 0.0], (len(left), 1)), np.tile([-2.0, 0.0, 0.0], (len(right), 1))])
    return np.concatenate([left, right]), v.astype(np.float32)


def run(x, v, frames=8, dt=1.0 / 480, gravity=(0.0, 0.0, -9.81), **params):
    ww = Whitewater(R_P, len(x) + 16, None, DOMAIN, gravity=gravity, **params)
    ids = np.arange(len(x), dtype=np.int32)
    out = None
    for f in range(frames):
        out = ww.step(x + v * f * dt, v, ids, f, dt if f else 0.0)
    return out


def place(ww, particles):
    """Put diffuse particles [(position, kind, life)] into a Whitewater by hand."""
    c = ww.cur
    ww.n_diffuse[None] = len(particles)
    for k, (pos, kind, life) in enumerate(particles):
        ww.dx[c][k] = pos
        ww.dv[c][k] = (0.0, 0.0, 0.0)
        ww.du[c][k] = (0.0, 0.0, 0.0)
        ww.dkind[c][k] = kind
        ww.dlife[c][k] = life
        ww.dsize[c][k] = 0.0005


def test_emission():
    rng = np.random.default_rng(1)
    water = block((-0.06, -0.06, -0.06), (0.06, 0.06, 0.06))
    still = rng.normal(0.0, 0.1, water.shape).astype(np.float32)           # solver noise, ~10 cm/s
    slosh = np.zeros_like(water)                                           # waves of 10 cm at 0.5 m/s
    slosh[:, 0] = 0.5 * np.sin(2 * np.pi * water[:, 2] / 0.1)
    slosh[:, 2] = 0.5 * np.cos(2 * np.pi * water[:, 0] / 0.1)
    falling = still + np.array([0.0, 0.0, -3.0], np.float32)               # a ball of water falling at 3 m/s
    x, v = slabs()
    counts = {}
    for label, xs, vs in (("still water", water, still), ("sloshing", water, slosh), ("falling ball", water, falling),
                          ("colliding slabs", x, v)):
        d = run(xs, vs)
        counts[label] = len(d["x"])
        print(f"{label:16s}: {len(d['x']):6d} diffuse particles, kinds {np.bincount(d['kind'], minlength=3)}")
    assert counts["still water"] == counts["sloshing"] == counts["falling ball"] == 0, "whitewater without a splash"
    assert counts["colliding slabs"] > 100, "colliding water made no whitewater"

    # the same slabs just poured out of a nozzle (ids that were not there in the first frame): too young
    ww = Whitewater(R_P, len(x) + 16, None, DOMAIN)
    ww.step(water, np.zeros_like(water), np.arange(len(water), dtype=np.int32), 0, 0.0)
    ids = np.arange(len(water), len(water) + len(x), dtype=np.int32)
    for f in range(1, 8):
        d = ww.step(x + v * f / 480, v, ids, f, 1.0 / 480)
    print(f"{'poured slabs':16s}: {len(d['x']):6d} diffuse particles in their first {7 / 480 * 1000:.0f} ms")
    assert len(d["x"]) == 0, "water younger than min_age emitted"

    # the same twice: emission is hashed; only the summation order of GPU atomics may differ, which
    # rarely moves a particle across a neighbour-count threshold (another kind, so another path)
    from scipy.spatial import cKDTree

    a, b = run(x, v), run(x, v)
    ka, kb = np.bincount(a["kind"], minlength=3), np.bincount(b["kind"], minlength=3)
    gap = cKDTree(b["x"]).query(a["x"])[0]
    print(f"second run: kinds {ka} / {kb}, {np.mean(gap > 1e-4):.3%} of the positions differ by more than 0.1 mm")
    assert np.abs(ka - kb).sum() <= 1e-3 * ka.sum() and np.mean(gap > 1e-4) < 1e-3, "two runs differ"
    print("emission ok")


def test_motion():
    water = block((-0.1, -0.1, -0.2), (0.1, 0.1, 0.1))
    ids = np.arange(len(water), dtype=np.int32)
    dt = 1.0 / 480
    for falling in (False, True):  # still water, and the same water falling freely
        ww = Whitewater(R_P, len(water) + 16, None, DOMAIN, bubble_rise=0.15)
        ww.step(water, np.zeros_like(water), ids, 0, 0.0)
        # a bubble in the water, a droplet above it, and foam on the surface about to dissolve (0.05 s left;
        # the kind follows the water around a particle: a bubble deep in it, foam among few neighbours)
        top = water[:, 2].max()
        place(ww, [((0.0, 0.0, -0.05), BUBBLE, 0.05), ((0.0, 0.0, 0.5), SPRAY, 0.05), ((0.05, 0.0, top + D), FOAM, 0.05)])
        drop = np.zeros(3, np.float32)
        for f in range(1, 49):  # 0.1 s
            t = f * dt
            v = np.zeros_like(water)
            if falling:
                v[:, 2] = -9.81 * t
                drop[2] = -4.905 * t * t
            d = ww.step(water + drop, v, ids, f, dt)
        kinds = np.bincount(d["kind"], minlength=3)
        bubble = d["x"][d["kind"] == BUBBLE][0]
        rise = (bubble[2] - drop[2] + 0.05) / 0.1  # relative to the water
        if falling:
            print(f"in water falling freely the bubble rose {rise:.3f} m/s relative to it")
            assert abs(rise) < 0.02, "a bubble in free fall must not rise"
            continue
        spray = d["x"][d["kind"] == SPRAY][0]
        fall = 0.5 - spray[2]
        print(f"bubble rose {rise:.3f} m/s (configured 0.15); droplet fell {fall * 1000:.1f} mm in 0.1 s "
              f"(free fall {0.5 * 9.81 * 0.01 * 1000:.1f} mm); foam after its lifetime: {kinds[FOAM]}")
        assert 0.12 < rise < 0.16, "bubble rise speed"
        assert 0.9 * 0.049 < fall < 0.0491, "spray must fall almost freely"
        assert kinds[FOAM] == 0 and kinds[SPRAY] == kinds[BUBBLE] == 1, "only foam dissolves"
    print("motion ok")


def test_events():
    x, v = slabs()
    ww = Whitewater(R_P, len(x) + 16, None, DOMAIN, foam_lifetime=(5.0, 5.0))
    ids = np.arange(len(x), dtype=np.int32)
    born = 0
    for f in range(8):
        d = ww.step(x + v * f / 480, v, ids, f, 1.0 / 480 if f else 0.0)
        born += int(d["born"])
    print(f"born {born} = alive {len(d['x'])}")
    assert born == len(d["x"]) > 100, "births must add up to the particles alive"

    # one drop above the deck, one above a pool of still water, one above a sheet of cloth (its points)
    deck = ColliderShapes.from_metadata([{"name": "deck", "kind": PLANE, "a": (0, 0, 0), "b": (0, 0, 1)}])
    pool = block((0.3, -0.1, 0.0), (0.5, 0.1, 0.05))
    cloth = block((-0.4, -0.1, 0.1), (-0.2, 0.1, 0.1 + D / 2))
    ww = Whitewater(R_P, len(pool) + 16, deck, DOMAIN, solid_capacity=len(cloth))
    pid = np.arange(len(pool), dtype=np.int32)
    zero = np.zeros_like(pool)
    ww.step(pool, zero, pid, 0, 0.0, cloth)
    place(ww, [((0.0, 0.0, 0.05), SPRAY, 5.0), ((0.4, 0.0, 0.25), SPRAY, 5.0), ((-0.3, 0.0, 0.2), SPRAY, 5.0)])
    drops = []
    for f in range(1, 145):  # 0.3 s
        d = ww.step(pool, zero, pid, f, 1.0 / 480, cloth)
        drops += [(f, *p, s, solid) for p, s, solid in zip(d["drops_x"], d["drops_speed"], d["drops_solid"])]
    print("drops (frame, x, z, speed, on a solid):",
          [(f, round(float(px), 2), round(float(pz), 3), round(float(s), 2), int(solid)) for f, px, py, pz, s, solid in drops])
    assert len(drops) == 3, "each drop must be recorded once"
    on_deck = [dr for dr in drops if dr[5] == 1 and abs(dr[1]) < 0.1][0]
    on_cloth = [dr for dr in drops if dr[5] == 1 and dr[1] < -0.2][0]
    water = [dr for dr in drops if dr[5] == 0][0]
    v_deck = np.sqrt(2 * 9.81 * 0.05)  # free fall from 5 cm (air drag is tiny)
    assert abs(on_deck[4] - v_deck) < 0.1 and abs(on_deck[3]) < 0.01, "deck landing"
    assert abs(on_cloth[3] - 0.1) < 3 * R_P, "the drop above the cloth lands on it"
    assert water[4] > 1.0 and 0.0 < water[3] < 0.08, "the other drop comes down into the pool"
    print("events ok")


if __name__ == "__main__":
    test_emission()
    test_motion()
    test_events()
