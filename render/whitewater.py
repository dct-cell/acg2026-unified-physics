"""Whitewater: spray, foam and air bubbles from an exported fluid simulation (Ihmsen et al. 2012),
as a sequential post-process on the GPU (the frames must be processed in order).

Generation, per water particle i and neighbour j within h (weight w = 1 - d/h):
    trapped air   I_ta = Phi( sum_j |v_ij| (1 - v_ij^ . x_ij^) w,  tau_ta )   water hitting water
    wave crest    I_wc = Phi( kappa_i if u_i^ . n_i >= 0.6 else 0,  tau_wc )   a convex surface moving
                  kappa_i = sum_{j: x_ji^ . n_i < 0} (1 - n_i . n_j) w            outwards
    energy        I_k  = Phi( |u_i|^2 / 2,  tau_k )                              (per unit mass)
    Phi(I, [a, b]) clamps (I - a) / (b - a) to [0, 1]; n_i is the surface normal (colour-field gradient,
    surface particles only). u_i = v_i - (weighted mean velocity of the neighbours): Ihmsen et al. use
    v_i, but then a ball of water in free fall (convex, moving along its normal, 6 J/kg) sprays from its
    underside; whitewater comes from motion relative to the surrounding water.
    n_i diffuse particles = I_k (k_ta I_ta + k_wc I_wc) dt, rounded stochastically; each starts in the
    cylinder that particle i sweeps in this step, with its velocity.
Kind, by the water particles within h of a diffuse particle: spray (< 6), foam (6..20), bubble (> 20);
spray turns into foam only once it is properly back in the water (>= 10), and particles born from a
wave crest start as spray (they are thrown off the surface).
    spray   ballistic, light air drag           v += dt (g - k_air v)
    foam    carried by the water                x += dt v_water
    bubble  rises through the water             v -> v_water + u_rise z (exponentially, time tau_bubble)
v_water is the water velocity interpolated from the particles (weights (1 - d^2/h^2)^3). Every diffuse
particle dissolves over its lifetime; spray that hits a collider is gone (it wetted the surface), and
particles leave at the domain bounds. Emission rates are per unit volume of water (scaled by
(r / r_ref)^3), so finer particles give the same amount of whitewater. Randomness comes from a hash
of (particle, frame, index), so the result does not depend on GPU thread order.

    python render/whitewater.py out/balloon --frames 96:640:1
(parameters: the render settings' whitewater.params, with --look / --set as for the renderer)
Writes <sim>/whitewater/NNNNN.npz: x, v (float16), kind (0 spray, 1 foam, 2 bubble), size (m), life;
and for the sound (audio/events.py) what happened since the previous frame: born (the last `born`
particles are new), and the drops of spray that came down, on water or on a solid: drops_x,
drops_speed (m/s, float16: relative to the water it fell into, or into the solid), drops_solid.
"""

import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acgsim.core.grid import NeighborGrid  # noqa: E402

SPRAY, FOAM, BUBBLE = 0, 1, 2
DEFAULTS = {
    "tau_ta": (1.5, 6.0),        # trapped air: neighbour-weighted collision speed (m/s)
    "tau_wc": (0.6, 2.5),        # wave crest: curvature sum
    "tau_k": (0.02, 0.5),        # kinetic energy per unit mass relative to the neighbours (J/kg)
    "k_ta": 400.0,               # diffuse particles per second per water particle at full trapped-air
    "k_wc": 400.0,               # ... and wave-crest potential, for particles of radius r_ref
    "r_ref": 0.002,              # m
    "lifetime": (0.8, 2.5),      # s, diffuse particles dissolve over this (random within the range)
    "k_air": 0.5,                # 1/s, drag of spray in air
    "bubble_rise": 0.15,         # m/s, rise of a bubble relative to the water (terminal velocity of ~1 mm)
    "tau_bubble": 0.02,          # s, how quickly a bubble takes on the water's velocity
    "spray_neighbours": 6,       # fewer water neighbours: spray
    "foam_neighbours": 10,       # spray needs this many to become foam again
    "bubble_neighbours": 20,     # more: bubble (in between: foam)
    "size": (0.0004, 0.0015),    # m, radius of a diffuse particle (random within the range)
    "max_particles": 4_000_000,
    "max_step": 1.0 / 2000.0,    # s, longest advection step
    "max_drops": 200_000,        # drops recorded per frame (for the sound)
}


@ti.func
def hash01(a, b, c):
    """Uniform number in [0, 1) from three integers (lowbias32 finaliser, as in the neighbour grid)."""
    h = ti.cast(a, ti.u32) * ti.u32(0x9E3779B1) + ti.cast(b, ti.u32) * ti.u32(0x85EBCA77) \
        + ti.cast(c, ti.u32) * ti.u32(0xC2B2AE3D)
    h ^= ti.bit_shr(h, 16)
    h *= ti.u32(0x7FEB352D)
    h ^= ti.bit_shr(h, 15)
    h *= ti.u32(0x846CA68B)
    h ^= ti.bit_shr(h, 16)
    return ti.cast(ti.bit_shr(h, 8), float) / 16777216.0


@ti.data_oriented
class Whitewater:
    """The diffuse particles live in one of two buffers (cur); compaction copies the survivors into the
    other. Kernels get the buffer as a template argument: Taichi bakes Python values into a kernel
    when it first compiles it, so reading self.cur inside a kernel would keep the first buffer."""

    def __init__(self, radius: float, capacity: int, colliders, domain, gravity=(0.0, 0.0, -9.81), **params):
        """capacity: most water particles in a frame; colliders: ColliderShapes (or None); domain: (lo, hi)."""
        p = dict(DEFAULTS)
        unknown = set(params) - set(p)
        if unknown:
            raise KeyError(f"unknown whitewater parameter(s) {sorted(unknown)}")
        p.update(params)
        self.p = p
        self.r = float(radius)
        self.h = 4.0 * self.r
        self.capacity = capacity
        self.colliders = colliders
        self.n_colliders = colliders.count if colliders is not None else 0
        self.gravity = ti.math.vec3(*gravity)
        self.lo = ti.math.vec3(*domain[0])
        self.hi = ti.math.vec3(*domain[1])
        self.m_max = int(p["max_particles"])

        self.fx = ti.Vector.field(3, float, shape=capacity)
        self.fv = ti.Vector.field(3, float, shape=capacity)
        self.fid = ti.field(ti.i32, shape=capacity)
        self.normal = ti.Vector.field(3, float, shape=capacity)
        self.count = ti.field(ti.i32, shape=capacity)          # diffuse particles to emit
        self.crest = ti.field(float, shape=capacity)
        self.raw = ti.Vector.field(4, float, shape=capacity)  # trapped air, crest, energy, |grad| (diagnostics)
        self.grid = NeighborGrid(capacity, self.h)
        # diffuse particles, double-buffered for compaction
        self.dx = [ti.Vector.field(3, float, shape=self.m_max) for _ in range(2)]
        self.dv = [ti.Vector.field(3, float, shape=self.m_max) for _ in range(2)]
        self.dkind = [ti.field(ti.i32, shape=self.m_max) for _ in range(2)]
        self.dlife = [ti.field(float, shape=self.m_max) for _ in range(2)]
        self.dsize = [ti.field(float, shape=self.m_max) for _ in range(2)]
        self.n_diffuse = ti.field(ti.i32, shape=())
        self.n_next = ti.field(ti.i32, shape=())
        # drops of spray that came down since the last frame: position, speed, on a solid (1) or water (0)
        self.drop_x = ti.Vector.field(3, float, shape=int(p["max_drops"]))
        self.drop_speed = ti.field(float, shape=int(p["max_drops"]))
        self.drop_solid = ti.field(ti.i32, shape=int(p["max_drops"]))
        self.n_drops = ti.field(ti.i32, shape=())
        self.cur = 0
        self.n_water = 0
        self.born = 0

    # ------------------------------------------------------------------ host API
    def step(self, x: np.ndarray, v: np.ndarray, ids: np.ndarray, frame: int, dt: float) -> dict:
        """Advance the diffuse particles by dt through the water state (x, v) of this frame, then emit
        new ones from it. Returns the diffuse particles of this frame (numpy)."""
        n = len(x)
        if n > self.capacity:
            raise ValueError("more water particles than the capacity")
        pad = np.zeros((self.capacity, 3), np.float32)
        pad[:n] = x
        self.fx.from_numpy(pad)
        pad[:n] = v
        self.fv.from_numpy(pad)
        pad_i = np.zeros(self.capacity, np.int32)
        pad_i[:n] = ids
        self.fid.from_numpy(pad_i)
        self.n_water = n
        self.grid.build(self.fx, n)
        self.n_drops[None] = 0
        self.born = 0
        if dt > 0.0:
            steps = max(1, int(math.ceil(dt / self.p["max_step"])))
            for _ in range(steps):
                self._advect(dt / steps, self.cur)
            self._compact()
            self._potentials(n, dt, frame)
            before = int(self.n_diffuse[None])
            self._emit(n, dt, frame, self.cur)
            self.born = int(self.n_diffuse[None]) - before
        return self.snapshot()

    def snapshot(self) -> dict:
        m = int(self.n_diffuse[None])
        c = self.cur
        k = min(int(self.n_drops[None]), int(self.p["max_drops"]))
        return {"x": self.dx[c].to_numpy()[:m].astype(np.float32), "v": self.dv[c].to_numpy()[:m].astype(np.float16),
                "kind": self.dkind[c].to_numpy()[:m].astype(np.uint8),
                "size": self.dsize[c].to_numpy()[:m].astype(np.float32),
                "life": self.dlife[c].to_numpy()[:m].astype(np.float16),
                "born": np.int64(self.born),
                "drops_x": self.drop_x.to_numpy()[:k].astype(np.float32),
                "drops_speed": self.drop_speed.to_numpy()[:k].astype(np.float16),
                "drops_solid": self.drop_solid.to_numpy()[:k].astype(np.uint8)}

    # ------------------------------------------------------------------ water sampling
    @ti.func
    def water_at(self, p):
        """Number of water particles within h of p and their weighted mean velocity."""
        g = self.grid
        cnt = 0
        vel = ti.Vector([0.0, 0.0, 0.0])
        wsum = 0.0
        c = g.cell_coord(p)
        for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
            bk = g.bucket(c + off)
            for k in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                j = g.sorted_id[k]
                q = 1.0 - (p - self.fx[j]).norm_sqr() / (self.h * self.h)
                if q > 0.0:
                    cnt += 1
                    wt = q * q * q
                    vel += wt * self.fv[j]
                    wsum += wt
        if wsum > 0.0:
            vel /= wsum
        return cnt, vel

    @ti.func
    def kind_of(self, cnt, previous):
        res = FOAM
        if cnt < self.p["spray_neighbours"] or (previous == SPRAY and cnt < self.p["foam_neighbours"]):
            res = SPRAY
        elif cnt > self.p["bubble_neighbours"]:
            res = BUBBLE
        return res

    # ------------------------------------------------------------------ kernels
    @ti.func
    def record_drop(self, x, speed, solid):
        s = ti.atomic_add(self.n_drops[None], 1)
        if s < self.drop_speed.shape[0]:
            self.drop_x[s] = x
            self.drop_speed[s] = speed
            self.drop_solid[s] = solid

    @ti.kernel
    def _advect(self, dt: float, c: ti.template()):
        rise = -self.p["bubble_rise"] * self.gravity.normalized()
        relax = ti.exp(-dt / self.p["tau_bubble"])
        for k in range(self.n_diffuse[None]):
            if self.dlife[c][k] <= 0.0:  # gone since an earlier substep (removed at the next compaction)
                continue
            x = self.dx[c][k]
            v = self.dv[c][k]
            cnt, vw = self.water_at(x)
            kind = self.kind_of(cnt, self.dkind[c][k])
            if kind != SPRAY and self.dkind[c][k] == SPRAY:  # spray came back down into the water (spray
                self.record_drop(x, (v - vw).norm(), 0)        # rejoining water it flies with is silent)
            if kind == SPRAY:
                v += dt * (self.gravity - self.p["k_air"] * v)
            elif kind == FOAM:
                v = vw
            else:
                v = vw + rise + (v - vw - rise) * relax
            x += dt * v
            self.dlife[c][k] -= dt
            if ti.static(self.n_colliders > 0):
                for ci in range(self.n_colliders):
                    dist, nrm = self.colliders.sdf(ci, x)
                    if dist < 0.0:
                        if kind == SPRAY and self.dlife[c][k] > 0.0:
                            self.dlife[c][k] = -1.0  # landed: gone
                            self.record_drop(x, ti.max(-v.dot(nrm), 0.0), 1)
                        x -= dist * nrm
                        v -= ti.min(v.dot(nrm), 0.0) * nrm
            if (x < self.lo).any() or (x > self.hi).any():
                self.dlife[c][k] = -1.0
            self.dx[c][k] = x
            self.dv[c][k] = v
            self.dkind[c][k] = kind

    def _compact(self):
        self._compact_into(self.cur, 1 - self.cur)
        self.cur = 1 - self.cur

    @ti.kernel
    def _compact_into(self, a: ti.template(), b: ti.template()):
        """Keep the particles that are alive (foam with life left, spray and bubbles until they leave)."""
        self.n_next[None] = 0
        for k in range(self.n_diffuse[None]):
            if self.dlife[a][k] > 0.0:
                s = ti.atomic_add(self.n_next[None], 1)
                self.dx[b][s] = self.dx[a][k]
                self.dv[b][s] = self.dv[a][k]
                self.dkind[b][s] = self.dkind[a][k]
                self.dlife[b][s] = self.dlife[a][k]
                self.dsize[b][s] = self.dsize[a][k]
        self.n_diffuse[None] = self.n_next[None]

    @ti.kernel
    def _potentials(self, n: ti.i32, dt: float, frame: ti.i32):
        """Surface normals, then the potentials and the number of diffuse particles per water particle."""
        g = self.grid
        h = self.h
        for i in range(n):
            xi = self.fx[i]
            grad = ti.Vector([0.0, 0.0, 0.0])
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for k in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    j = g.sorted_id[k]
                    r = xi - self.fx[j]
                    d = r.norm()
                    if 1e-9 < d < h:
                        grad += (h - d) ** 2 / d * r  # spiky-kernel colour-field gradient (up to a constant)
            self.normal[i] = grad.normalized(1e-12) if grad.norm() > 0.25 * h * h else ti.Vector([0.0, 0.0, 0.0])
            self.raw[i][3] = grad.norm() / (h * h)
        for i in range(n):
            xi = self.fx[i]
            vi = self.fv[i]
            ni = self.normal[i]
            v_diff = 0.0
            kappa = 0.0
            v_mean = ti.Vector([0.0, 0.0, 0.0])
            w_sum = 0.0
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for k in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    j = g.sorted_id[k]
                    r = xi - self.fx[j]
                    d = r.norm()
                    if 1e-9 < d < h:
                        w = 1.0 - d / h
                        vij = vi - self.fv[j]
                        vn = vij.norm()
                        if vn > 1e-9:
                            v_diff += vn * (1.0 - vij.dot(r) / (vn * d)) * w
                        if ni.norm() > 0.0 and (-r).dot(ni) < 0.0:
                            kappa += (1.0 - ni.dot(self.normal[j])) * w
                        v_mean += w * self.fv[j]
                        w_sum += w
            u = vi - v_mean / ti.max(w_sum, 1e-9) if w_sum > 0.0 else vi
            speed = u.norm()
            if speed < 1e-9 or u.dot(ni) < 0.6 * speed:
                kappa = 0.0
            self.raw[i][0] = v_diff
            self.raw[i][1] = kappa
            self.raw[i][2] = 0.5 * speed * speed
            i_ta = self.clamp01(v_diff, self.p["tau_ta"])
            i_wc = self.clamp01(kappa, self.p["tau_wc"])
            i_k = self.clamp01(0.5 * speed * speed, self.p["tau_k"])
            scale = (self.r / self.p["r_ref"]) ** 3 * dt
            n_ta = i_k * self.p["k_ta"] * i_ta * scale
            n_wc = i_k * self.p["k_wc"] * i_wc * scale
            u0 = hash01(self.fid[i], frame, 0x5EED)
            self.count[i] = ti.cast(ti.floor(n_ta + n_wc + u0), ti.i32)
            self.crest[i] = n_wc / ti.max(n_ta + n_wc, 1e-12)  # share of the emission thrown off a crest

    @ti.func
    def clamp01(self, value, bounds):
        return ti.min(ti.max((value - bounds[0]) / (bounds[1] - bounds[0]), 0.0), 1.0)

    @ti.kernel
    def _emit(self, n: ti.i32, dt: float, frame: ti.i32, c: ti.template()):
        """New diffuse particles in the cylinder each water particle sweeps in this step."""
        for i in range(n):
            for e in range(self.count[i]):
                s = ti.atomic_add(self.n_diffuse[None], 1)
                if s < self.m_max:
                    vi = self.fv[i]
                    speed = vi.norm()
                    axis = vi / ti.max(speed, 1e-9)
                    helper = ti.Vector([1.0, 0.0, 0.0]) if ti.abs(axis[0]) < 0.9 else ti.Vector([0.0, 1.0, 0.0])
                    e1 = axis.cross(helper).normalized()
                    e2 = axis.cross(e1)
                    fid = self.fid[i]
                    rr = self.r * ti.sqrt(hash01(fid, frame, 4 * e + 1))
                    th = 2.0 * math.pi * hash01(fid, frame, 4 * e + 2)
                    hh = hash01(fid, frame, 4 * e + 3) * speed * dt
                    radial = rr * (ti.cos(th) * e1 + ti.sin(th) * e2)
                    x = self.fx[i] + radial + hh * axis
                    cnt, _ = self.water_at(x)
                    u = hash01(fid, frame, 4 * e + 4)
                    thrown = u < self.crest[i]  # a crest throws spray off the surface
                    self.dx[c][s] = x
                    self.dv[c][s] = vi + radial / self.r * 0.1 * speed  # a little spread
                    self.dkind[c][s] = SPRAY if thrown else self.kind_of(cnt, FOAM)
                    self.dlife[c][s] = self.p["lifetime"][0] + u * (self.p["lifetime"][1] - self.p["lifetime"][0])
                    self.dsize[c][s] = self.p["size"][0] + (1.0 - u) * (self.p["size"][1] - self.p["size"][0])
        if self.n_diffuse[None] > self.m_max:
            self.n_diffuse[None] = self.m_max


def main():
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Spray, foam and bubbles for an exported simulation")
    ap.add_argument("sim_dir")
    ap.add_argument("--frames", default=None, help="start:stop:step[,...] (default: all); processed in order")
    ap.add_argument("--out", default="whitewater", help="output directory inside sim_dir")
    ap.add_argument("--look", nargs="*", default=[], help="look files, as for the renderer (whitewater.params)")
    ap.add_argument("--set", nargs="*", default=[], help="single render settings, e.g. whitewater.params.k_ta=600")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--arch", default="gpu")
    args = ap.parse_args()

    from acgsim import ti_setup
    from acgsim.config import Stamp, parse_frames
    from acgsim.export import frame_files, load_frame, load_meta, npz_shape, save_npz
    from render.blender.acgblend.settings import resolve

    sim = Path(args.sim_dir)
    meta = load_meta(sim)
    files = frame_files(sim)
    frames = sorted(f for f in (parse_frames(args.frames) if args.frames else files) if f in files)
    params = resolve(meta.get("render", {}), args.look, args.set)["whitewater"]["params"]
    out = sim / args.out
    # whitewater is a sequence: a run starts from scratch and writes every frame, unless all are there
    reuse = Stamp(out, {"frames": frames, "params": params}).check(has_files=any(out.glob("*.npz")), force=args.force)
    if reuse and all((out / f"{f:05d}.npz").exists() for f in frames):
        print(f"[whitewater] {out} is up to date")
        return
    ti_setup.init(args.arch)
    from acgsim.physics.colliders import ColliderShapes

    colliders = ColliderShapes.from_metadata(meta["colliders"]) if meta["colliders"] else None
    cap = max(npz_shape(files[f], "fluid_x")[0] for f in frames) + 1024
    ww = Whitewater(meta["radius"], cap, colliders, (meta["domain"]["min"], meta["domain"]["max"]), **params)
    prev_t = None
    for f in frames:
        t0 = time.perf_counter()
        fr = load_frame(files[f])
        ids = fr["fluid_id"] if "fluid_id" in fr else np.arange(len(fr["fluid_x"]), dtype=np.int32)
        t = float(fr["time"])
        d = ww.step(fr["fluid_x"], fr["fluid_v"], ids, f, 0.0 if prev_t is None else t - prev_t)
        prev_t = t
        save_npz(out / f"{f:05d}.npz", d)
        kinds = np.bincount(d["kind"], minlength=3)
        print(f"[whitewater] {f:05d}: {len(d['x'])} diffuse particles (spray {kinds[0]}, foam {kinds[1]}, "
              f"bubbles {kinds[2]}) ({time.perf_counter() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
