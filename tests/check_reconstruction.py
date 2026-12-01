"""Checks of the water surface reconstruction (render/reconstruct.py).

Run:  .venv/bin/python tests/check_reconstruction.py

1. A ball of lattice particles gives an outward-oriented closed surface whose radius matches the
   volume the particles represent, for the default iso level (and is meshed once even when it sits
   inside a ring of water: clusters only splat their own particles).
2. Mirror particles: a half ball resting on a plane meets it at its full radius (without them the
   surface curls under, a rounded rim one kernel wide), and a one-particle film on the plane comes
   out as a continuous sheet.
3. Calm smoothing: a still water surface with particle-scale bumps comes out flatter; the same
   surface moving as a whole (a falling ball of water) is left as it is.
4. Droplets: isolated particles leave the surface and are returned as droplets.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "render"))
from acgsim import ti_setup  # noqa: E402

ti_setup.init("gpu")
from acgsim.physics.colliders import ColliderShapes  # noqa: E402
from acgsim.scene import PLANE, Collider  # noqa: E402
from reconstruct import DEFAULT_ISO, AnisotropicReconstructor  # noqa: E402

R_P = 0.0045
D = 2 * R_P
PLANE_ONLY = ColliderShapes([Collider(PLANE, a=(0, 0, 0), b=(0, 0, 1), name="deck")])


def lattice(lo, hi):
    axes = [np.arange(a, b, D) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def reconstructor(n, **kw):
    return AnisotropicReconstructor(R_P, n + 16, voxel=0.7 * R_P, colliders=PLANE_ONLY, **kw)


def tilt_p90(s, region):
    v, nrm = s["vertices"], s["normals"]
    sel = region(v) & (nrm[:, 2] > 0.5)
    return np.percentile(np.degrees(np.arccos(np.clip(nrm[sel, 2], -1, 1))), 90)


def test_ball():
    pts = lattice((-0.1,) * 3, (0.1,) * 3)
    pts = pts[np.linalg.norm(pts, axis=1) < 0.08].astype(np.float32)
    target = (len(pts) * D ** 3 * 3 / (4 * np.pi)) ** (1 / 3)
    ring = lattice((-0.4, -0.4, -0.03), (0.4, 0.4, 0.03))
    rho = np.hypot(ring[:, 0], ring[:, 1])
    ring = ring[(rho > 0.3) & (rho < 0.36)]
    rec = AnisotropicReconstructor(R_P, len(pts) + len(ring) + 16, voxel=0.7 * R_P)
    for iso in (DEFAULT_ISO - 0.1, DEFAULT_ISO, DEFAULT_ISO + 0.1):
        s = rec.reconstruct(pts, iso=iso)
        v, f = s["vertices"], s["faces"]
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        outward = np.mean((fn * v[f].mean(1)).sum(1) > 0)
        radius = np.linalg.norm(v, axis=1).mean()
        print(f"ball, iso {iso:.2f}: {len(f)} triangles, outward {100 * outward:.0f}%, "
              f"radius {radius:.4f} vs volume-equivalent {target:.4f} ({100 * (radius / target - 1):+.1f}%)")
        if iso == DEFAULT_ISO:
            assert outward > 0.99 and abs(radius / target - 1) < 0.02
            alone = len(v)
    # the same ball inside a ring of water: its surface must come out exactly once
    s = rec.reconstruct(np.concatenate([pts, ring]).astype(np.float32), iso=DEFAULT_ISO)
    inner = np.linalg.norm(s["vertices"], axis=1) < 0.12
    print(f"ball inside a ring: {inner.sum()} vertices on the ball ({alone} alone)")
    assert abs(inner.sum() - alone) <= 0.01 * alone, "the ball is meshed twice (or not at all)"


def test_mirror():
    half = lattice((-0.1, -0.1, R_P), (0.1, 0.1, 0.1))
    radius = 0.07
    half = half[np.linalg.norm(half - [0.0, 0.0, 0.0], axis=1) < radius].astype(np.float32)
    film = lattice((-0.1, -0.1, R_P), (0.1, 0.1, R_P + 0.5 * D))
    film = film[np.hypot(film[:, 0], film[:, 1]) < 0.08].astype(np.float32)
    for label, kw in (("plain", {}), ("mirrored", {"ghosts": [0]})):
        rec = reconstructor(len(half), **kw)
        v = rec.reconstruct(half)["vertices"]
        ring = v[(v[:, 2] > 0.0) & (v[:, 2] < 0.5 * R_P)]
        contact = np.hypot(ring[:, 0], ring[:, 1]).max() if len(ring) else 0.0
        s = reconstructor(len(film), **kw).reconstruct(film)
        top = s["vertices"][(s["vertices"][:, 2] > 0.0) & (s["normals"][:, 2] > 0.5)]
        cells = np.unique(np.floor(top[:, :2] / D).astype(int), axis=0)
        disc = lattice((-0.08, -0.08, 0.0), (0.08, 0.08, 0.001))
        inside = np.floor(disc[np.hypot(disc[:, 0], disc[:, 1]) < 0.07][:, :2] / D).astype(int)
        covered = np.mean([tuple(c) in set(map(tuple, cells)) for c in inside])
        print(f"{label:9s}: half ball meets the plane at radius {contact * 1000:.1f} mm (ball {radius * 1000:.0f} mm), "
              f"one-particle film covers {100 * covered:.0f}% of its disc")
        if kw:
            assert contact > radius - 1.5 * R_P, "the mirrored half ball does not reach the plane at its radius"
            assert covered > 0.97, "the mirrored film has holes"
        else:
            plain_contact = contact
    assert contact > plain_contact


def test_calm():
    rng = np.random.default_rng(4)
    slab = lattice((-0.12, -0.12, 0.05), (0.12, 0.12, 0.12)).astype(np.float32)
    top = slab[:, 2] > slab[:, 2].max() - 1.5 * D
    slab[top, 2] += rng.normal(0.0, 0.35 * R_P, top.sum()).astype(np.float32)  # particle-scale bumps
    still = np.zeros_like(slab)
    falling = np.tile(np.float32([0.3, 0.0, -3.0]), (len(slab), 1))  # moving as a whole, like the water ball
    middle = lambda v: (np.abs(v[:, 0]) < 0.08) & (np.abs(v[:, 1]) < 0.08) & (v[:, 2] > 0.1)  # noqa: E731
    tilts = {}
    for label, vel, kw in (("plain", still, {}), ("calm blur, still", still, {"calm_blur": 2.0}),
                           ("calm blur, falling", falling, {"calm_blur": 2.0})):
        s = reconstructor(len(slab), **kw).reconstruct(slab, vel, smooth=8)
        tilts[label] = tilt_p90(s, middle)
        print(f"{label:20s}: surface normals tilt p90 {tilts[label]:.2f} deg")
    assert tilts["calm blur, still"] < 0.6 * tilts["plain"], "calm water was not smoothed"
    assert abs(tilts["calm blur, falling"] - tilts["plain"]) < 0.1 * tilts["plain"], "moving water was smoothed"


def test_droplets():
    blob = lattice((-0.05,) * 3, (0.05,) * 3)
    blob = blob[np.linalg.norm(blob, axis=1) < 0.04]
    loose = np.array([[0.2, 0.0, 0.0], [0.0, 0.25, 0.1], [0.2, 0.2, 0.2]])
    pts = np.concatenate([blob, loose]).astype(np.float32)
    s = AnisotropicReconstructor(R_P, len(pts) + 16, voxel=0.7 * R_P, droplet_neighbours=4).reconstruct(pts)
    far = np.linalg.norm(s["vertices"], axis=1) > 0.1
    print(f"droplets: {len(s['droplet_x'])} returned, {far.sum()} surface vertices away from the blob")
    assert len(s["droplet_x"]) == len(loose) and far.sum() == 0


if __name__ == "__main__":
    test_ball()
    test_mirror()
    test_calm()
    test_droplets()
    print("ok")
