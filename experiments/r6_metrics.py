"""Numbers to compare the candidates of experiments/r6.sh by, read from their exported frames.

    .venv/bin/python experiments/r6_metrics.py out/r6/B* out/r6/W*

backyard (litres, metres): what the can poured; just before the corner slips (frame 386) what is in
the hammock and what has reached the deck (spilt or leaked); at the end (frame 598) what is left in
the hammock and the puddle on the deck: its water, wet area, holes (dry share of the area inside
its outline, on cells 2.5 spacings wide), radius around its centre holding 90 % of it; how far each
duck ended up from the middle of the hammock.
balloon: where the ball of water meets the tub's water (distance of its centre from the tub's axis),
how high the crown (frames 380-470) and the jet (470-639) rise above the still water, and how much
water is outside the tub at the end.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim.export import frame_files, load_meta  # noqa: E402


def read(files, frame, key):
    """One array of an exported frame (the nearest exported one), without loading the others."""
    f = min(files, key=lambda k: abs(k - frame))
    with np.load(files[f]) as z:
        return z[key]


def litres(n, r):
    return n * (2.0 * r) ** 3 * 1e3


def puddle(x, r):
    """Water on the deck: litres, wet area (m2), dry share inside its outline, radius holding 90 %."""
    deck = x[x[:, 2] < 0.04]
    if len(deck) < 20:
        return litres(len(deck), r), 0.0, 0.0, 0.0
    cell = 2.5 * 2.0 * r
    ij = np.floor((deck[:, :2] - deck[:, :2].min(0)) / cell).astype(int)
    wet = np.zeros(ij.max(0) + 1, bool)
    wet[ij[:, 0], ij[:, 1]] = True
    inside = ndimage.binary_fill_holes(wet)
    dist = np.linalg.norm(deck[:, :2] - deck[:, :2].mean(0), axis=1)
    return (litres(len(deck), r), wet.sum() * cell * cell, 1.0 - wet.sum() / inside.sum(),
            float(np.percentile(dist, 90)))


def backyard(sim, meta):
    r, files = meta["radius"], frame_files(sim)
    last = max(files)
    before = read(files, 386, "fluid_x")
    hammock = lambda x: (x[:, 2] > 0.1) & (np.abs(x[:, :2]) < 0.6).all(1)  # noqa: E731
    end = read(files, last, "fluid_x")
    deck_l, area, holes, size = puddle(end, r)
    ducks = ", ".join(f"{d:.2f}" for d in np.linalg.norm(read(files, last, "rigid_com")[:, :2], axis=1))
    held, spilt, left = (litres(n, r) for n in (hammock(before).sum(), (before[:, 2] < 0.05).sum(), hammock(end).sum()))
    return (f"poured {litres(len(end), r):5.2f} l | before the slip: hammock {held:5.2f} l, deck {spilt:4.2f} l | "
            f"end: hammock {left:4.2f} l, puddle {deck_l:4.2f} l on {area:4.2f} m2, holes {100 * holes:4.1f} %, "
            f"90 % within {size:4.2f} m | ducks at {ducks} m")


def balloon(sim, meta):
    r, files = meta["radius"], frame_files(sim)
    tub = next(c for c in meta["colliders"] if c["name"] == "tub")
    rim_r = tub["b"][1] + tub["thickness"]  # outer radius at the rim
    ids0, x0 = read(files, 300, "fluid_id"), read(files, 300, "fluid_x")  # the ball is falling
    still = x0[x0[:, 2] < 0.4]
    level = float(np.percentile(still[:, 2], 99.5)) + r  # the still water's surface
    ball = ids0[x0[:, 2] > 0.4]
    hit, offset = None, float("nan")
    for f in range(320, 420, 2):
        ids, x = read(files, f, "fluid_id"), read(files, f, "fluid_x")
        b = x[np.isin(ids, ball)]
        if len(b) and np.percentile(b[:, 2], 1) < level + 0.005:
            hit, offset = f, float(np.linalg.norm(b[:, :2].mean(0)))
            break
    crown = max(np.percentile(x[np.hypot(x[:, 0], x[:, 1]) < tub["b"][1], 2], 99.5)
                for x in (read(files, f, "fluid_x") for f in range(380, 471, 6))) - level
    jet = max(np.percentile(x[np.hypot(x[:, 0], x[:, 1]) < 0.06, 2], 99.9)
              for x in (read(files, f, "fluid_x") for f in range(470, max(files) + 1, 6))) - level
    end = read(files, max(files), "fluid_x")
    out = litres((np.hypot(end[:, 0], end[:, 1]) > rim_r + 0.01).sum(), r)
    return (f"still water {100 * level:4.1f} cm high | meets it at frame {hit} {100 * offset:4.1f} cm off the axis | "
            f"crown {100 * crown:5.1f} cm, jet {100 * jet:5.1f} cm above it | outside the tub at the end {out:5.3f} l")


def main():
    for sim in sys.argv[1:]:
        meta = load_meta(sim)
        line = backyard(sim, meta) if meta["name"] == "backyard" else balloon(sim, meta)
        print(f"{Path(sim).name:4s} {line}", flush=True)


if __name__ == "__main__":
    main()
