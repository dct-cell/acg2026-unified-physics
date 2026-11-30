"""Wet surfaces: where water has touched the deck, the inside of the tub and the rigid bodies, and when.

A sequential post-process over the exported frames (render/blender/acgblend/wet.py draws the result):

  * maps of the deck (world x, y) and of the tub's inner wall (angle around its axis, height). A texel
    is wet when a water particle is within contact distance (2r) of that surface; it stores the first
    and the last time it was wet. A renderer then needs only its own frame's time t for the wetness
        wet(t) = [t >= t_first] exp(-max(t - t_last, 0) / dry_time)
    (wood dries slowly), so frames can still be rendered in any order, on any GPU.
  * bodies: the share of a body's particles with water within 2r, per frame, rising at once and
    drying exponentially; non-porous bodies (rubber ducks) only get a wet sheen from it.

    python render/wetmaps.py out/backyard --frames 0:600:1
Writes <sim>/wet/maps.npz: per map "<name>_first", "<name>_last" (float32, inf = never wet) and
"<name>_meta" (JSON), and "bodies_frames", "bodies_wet" (frames x bodies).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acgsim.core.grid import NeighborGrid  # noqa: E402

NEVER = np.float32(np.inf)
MAX_TEXELS = 4096


def plan_maps(meta, texel=None):
    """The maps of a scene: a plane collider named "deck" and a tub collider named "tub"."""
    r = meta["radius"]
    lo, hi = np.asarray(meta["domain"]["min"], float), np.asarray(meta["domain"]["max"], float)
    maps = []
    for c in meta["colliders"]:
        if c["name"] == "deck" and c["kind"] == 0:
            size = hi[:2] - lo[:2]
            t = max(texel or r, float(size.max()) / MAX_TEXELS)
            maps.append({"name": "deck", "kind": "plane", "z": float(c["a"][2]), "origin": lo[:2].tolist(),
                         "texel": t, "shape": [int(math.ceil(size[0] / t)), int(math.ceil(size[1] / t))]})
        elif c["name"] == "tub" and c["kind"] == 2:
            (cx, cy, z0), (r0, r1, height) = c["a"], c["b"]
            t = texel or r
            maps.append({"name": "tub", "kind": "tub_inner", "center": [cx, cy], "z0": z0, "height": height,
                         "r0": r0, "r1": r1, "texel": t,
                         "shape": [int(math.ceil(2 * math.pi * r1 / t)), int(math.ceil(height / t))]})
    return maps


@ti.data_oriented
class WetMaps:
    def __init__(self, meta, capacity, maps):
        from acgsim.physics.colliders import ColliderShapes

        self.r = meta["radius"]
        self.contact = 2.0 * self.r
        self.maps = maps
        self.names = [c["name"] for c in meta["colliders"]]
        self.colliders = ColliderShapes.from_metadata(meta["colliders"])
        self.fx = ti.Vector.field(3, float, shape=capacity)
        self.first = [ti.field(float, shape=tuple(m["shape"])) for m in maps]
        self.last = [ti.field(float, shape=tuple(m["shape"])) for m in maps]
        for f in self.first:
            f.fill(float("inf"))
        for f in self.last:
            f.fill(-float("inf"))
        # contact samples of each body, in its frame: its particles (or the render mesh of older exports)
        bodies = [np.asarray(b.get("points") or b["vertices"], np.float32) for b in meta["rigids"]]
        self.n_bodies = len(bodies)
        n_pts = max(1, sum(len(b) for b in bodies))
        self.bq = ti.Vector.field(3, float, shape=n_pts)    # body particles in the body frame
        self.bowner = ti.field(ti.i32, shape=n_pts)
        self.bx = ti.Vector.field(3, float, shape=n_pts)
        self.touch = ti.field(ti.i32, shape=max(1, self.n_bodies))
        self.n_pts = 0
        if bodies:
            q = np.concatenate(bodies)
            owner = np.concatenate([np.full(len(b), k, np.int32) for k, b in enumerate(bodies)])
            self.bq.from_numpy(q)
            self.bowner.from_numpy(owner)
            self.n_pts = len(q)
            self.per_body = np.bincount(owner, minlength=self.n_bodies)
        self.grid = NeighborGrid(capacity, self.contact)

    def add(self, x: np.ndarray, t: float, com=None, R=None):
        """Record the water of one frame (time t); returns the share of each body's particles in contact."""
        n = len(x)
        pad = np.zeros((self.fx.shape[0], 3), np.float32)
        pad[:n] = x
        self.fx.from_numpy(pad)
        for k, m in enumerate(self.maps):
            ci = self.names.index(m["name"])
            if m["kind"] == "plane":
                self._splat_plane(n, ci, t, self.first[k], self.last[k], m["origin"][0], m["origin"][1], m["texel"])
            else:
                self._splat_tub(n, ci, t, self.first[k], self.last[k], m["center"][0], m["center"][1], m["z0"],
                                m["texel"])
        if not self.n_bodies or com is None:
            return np.zeros(self.n_bodies)
        world = np.zeros((self.bx.shape[0], 3), np.float32)
        owner = self.bowner.to_numpy()[: self.n_pts]
        q = self.bq.to_numpy()[: self.n_pts]
        world[: self.n_pts] = np.einsum("kij,kj->ki", R[owner], q) + com[owner]
        self.bx.from_numpy(world)
        self.grid.build(self.fx, n)
        self._touch(self.n_pts)
        return self.touch.to_numpy()[: self.n_bodies] / np.maximum(self.per_body, 1)

    def result(self) -> dict:
        out = {}
        for k, m in enumerate(self.maps):
            first, last = self.first[k].to_numpy(), self.last[k].to_numpy()
            last[~np.isfinite(first)] = np.inf
            out[f"{m['name']}_first"] = first.astype(np.float32)
            out[f"{m['name']}_last"] = last.astype(np.float32)
            out[f"{m['name']}_meta"] = np.array(json.dumps(m))
        return out

    # ------------------------------------------------------------------ kernels
    @ti.func
    def mark(self, first: ti.template(), last: ti.template(), a, b, t, wrap_a: ti.template()):
        """Mark the 3x3 texels around (a, b) (a disc of about the contact radius at the default texel)."""
        na, nb = first.shape[0], first.shape[1]
        for da, db in ti.static(ti.ndrange((-1, 2), (-1, 2))):
            ia = a + da
            ib = b + db
            if ti.static(wrap_a):
                ia = (ia + na) % na
            if 0 <= ia < na and 0 <= ib < nb:
                ti.atomic_min(first[ia, ib], t)
                ti.atomic_max(last[ia, ib], t)

    @ti.kernel
    def _splat_plane(self, n: ti.i32, ci: ti.i32, t: float, first: ti.template(), last: ti.template(),
                     ox: float, oy: float, texel: float):
        for i in range(n):
            x = self.fx[i]
            dist, _ = self.colliders.sdf(ci, x)
            if dist < self.contact:
                a = ti.cast(ti.floor((x[0] - ox) / texel), ti.i32)
                b = ti.cast(ti.floor((x[1] - oy) / texel), ti.i32)
                self.mark(first, last, a, b, t, False)

    @ti.kernel
    def _splat_tub(self, n: ti.i32, ci: ti.i32, t: float, first: ti.template(), last: ti.template(),
                   cx: float, cy: float, z0: float, texel_z: float):
        """Only the inner face counts: the collider's normal there points towards the axis. Columns are
        the angle around the axis (0 .. 2 pi, wrapping), rows the height above the tub's floor."""
        for i in range(n):
            x = self.fx[i]
            dist, nrm = self.colliders.sdf(ci, x)
            radial = ti.Vector([x[0] - cx, x[1] - cy])
            if dist < self.contact and nrm[0] * radial[0] + nrm[1] * radial[1] < 0.0:
                theta = ti.atan2(radial[1], radial[0]) + math.pi
                a = ti.cast(ti.floor(theta / (2.0 * math.pi) * first.shape[0]), ti.i32)
                b = ti.cast(ti.floor((x[2] - z0) / texel_z), ti.i32)
                self.mark(first, last, a, b, t, True)

    @ti.kernel
    def _touch(self, m: ti.i32):
        g = self.grid
        for b in range(self.n_bodies):
            self.touch[b] = 0
        for k in range(m):
            p = self.bx[k]
            wet = 0
            c = g.cell_coord(p)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for s in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    if (p - self.fx[g.sorted_id[s]]).norm_sqr() < self.contact * self.contact:
                        wet = 1
            if wet == 1:
                ti.atomic_add(self.touch[self.bowner[k]], 1)


def body_wetness(contact: np.ndarray, times: np.ndarray, dry_time: float, gain: float = 4.0) -> np.ndarray:
    """Per-frame wetness of the bodies: gain x contact share (capped at 1) whenever that is higher,
    otherwise drying exponentially (frames x bodies)."""
    wet = np.zeros_like(contact)
    for k in range(len(times)):
        prev = wet[k - 1] * math.exp(-(times[k] - times[k - 1]) / dry_time) if k else 0.0
        wet[k] = np.maximum(prev, np.minimum(gain * contact[k], 1.0))
    return wet


def main():
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Wet maps of the deck, the tub and the bodies")
    ap.add_argument("sim_dir")
    ap.add_argument("--frames", default=None, help="start:stop:step[,...] (default: all); processed in order")
    ap.add_argument("--out", default="wet")
    ap.add_argument("--texel", type=float, default=None, help="texel size in metres (default: particle radius)")
    ap.add_argument("--dry-time", type=float, default=20.0, help="s, how long the bodies stay wet")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--arch", default="gpu")
    args = ap.parse_args()

    from acgsim import ti_setup
    from acgsim.config import Stamp, parse_frames
    from acgsim.export import frame_files, load_frame, load_meta, npz_shape, save_npz

    sim = Path(args.sim_dir)
    meta = load_meta(sim)
    files = frame_files(sim)
    frames = sorted(f for f in (parse_frames(args.frames) if args.frames else files) if f in files)
    out = sim / args.out
    reuse = Stamp(out, {"frames": frames, "texel": args.texel, "dry_time": args.dry_time}).check(
        has_files=(out / "maps.npz").exists(), force=args.force)
    if reuse and (out / "maps.npz").exists():
        print(f"[wet] {out} is up to date")
        return
    ti_setup.init(args.arch)
    maps = plan_maps(meta, args.texel)
    cap = max(npz_shape(files[f], "fluid_x")[0] for f in frames) + 1024
    wm = WetMaps(meta, cap, maps)
    times, contact = [], []
    t0 = time.perf_counter()
    for f in frames:
        fr = load_frame(files[f])
        times.append(float(fr["time"]))
        contact.append(wm.add(fr["fluid_x"], times[-1], fr.get("rigid_com"), fr.get("rigid_R")))
    result = wm.result()
    result["bodies_frames"] = np.asarray(frames, np.int32)
    result["bodies_wet"] = body_wetness(np.asarray(contact).reshape(len(frames), -1), np.asarray(times),
                                        args.dry_time).astype(np.float32)
    save_npz(out / "maps.npz", result)
    for m in maps:
        wet = np.isfinite(result[f"{m['name']}_first"]).mean()
        print(f"[wet] {m['name']}: {m['shape'][0]} x {m['shape'][1]} texels of {m['texel'] * 1000:.1f} mm, "
              f"{100 * wet:.1f}% ever wet")
    print(f"[wet] {len(frames)} frames in {time.perf_counter() - t0:.1f}s -> {out / 'maps.npz'}")


if __name__ == "__main__":
    main()
