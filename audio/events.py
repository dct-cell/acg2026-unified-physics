"""What happens in a simulation that makes a sound, when and where (for audio/mix.py).

Read from the exported frames in order (and from the whitewater stage, if it ran):
  impacts  water suddenly losing mechanical energy at its surface. Per particle, matched across
           frames by fluid_id, the kinetic plus potential energy it lost between two frames;
           particles losing it faster than IMPACT_RATE (W/kg) while being pushed harder than
           IMPACT_ACCEL (beyond gravity) count with the share of them that is surface (how empty
           their neighbourhood is): sound comes from where water meets air or a solid, not from
           flow inside the water. They are grouped in space (connected cells of CELL m), and each
           group is one impact of that frame: position, power (W) and energy (J, power times the
           frame's time), mass, mean speed before, and what
           it hit: a collider within 2r ("deck": the deck, the tub), cloth within 2.5r ("cloth"),
           or else "water". Free fall keeps its energy; calm water and a ball of water wobbling in
           the air lose some to the solver's damping, but gently (well under 4 g).
  pour     the same for water an emitter let go of in the last POUR_WINDOW seconds: the stream
           landing, a continuous sound of its own
  bubbles  bubbles born in the whitewater (a sample of them per frame, each standing for `weight`)
  drops    spray coming down, on water or on a solid (sampled the same way)
  hits     rigid bodies whose velocity jumps beyond what gravity does (contact impulses): body,
           material (render settings audio.materials, by name), change of speed, what it hit; a body
           at rest that suddenly moves was thrown (releases)
  flights  the speed of every rigid body over time (fast ones whoosh)
  tears    cloth triangles torn, bursts within 30 ms merged (a balloon popping)
  snaps    cloth kinetic energy halving within 50 ms after a fast peak (rubber slapping back)
  slips    pinned cloth corners that come loose, and clinks where they come down on the deck
Times are simulated seconds (an exported frame f is the state at time (f + 1) / fps).

    python audio/events.py out/balloon        writes out/balloon/audio/events.json
    (--look / --set as for the renderer: they may change audio.materials and whitewater.dir)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from acgsim.scene import PLANE, TANK, TUB, WATER_DENSITY  # noqa: E402

G = 9.81
IMPACT_RATE = 30.0   # W/kg: water losing energy faster than this ...
IMPACT_ACCEL = 40.0  # m/s^2: ... and pushed this hard (beyond gravity) is hitting something
CELL = 0.06          # m: impact particles in touching cells of this size are one impact
POUR_WINDOW = 0.6    # s: water this young (from an emitter) is the pour
HIT_ACCEL = 30.0     # m/s^2 beyond gravity: a body hit something
SAMPLES = 64         # bubbles and drops kept per frame (the others are represented by a weight)
VERSION = 3          # of the detectors: events.json made by another version is detected again
BUBBLE_SCALE = 6.7   # the render size of a diffuse particle (0.15-0.6 mm) stands for entrained bubbles of
                     # 1-4 mm, whose notes (0.8-3 kHz) are what splashes sound like
COLUMNS = {
    "impacts": ["t", "x", "y", "z", "power", "energy", "mass", "speed", "surface"],
    "pour": ["t", "x", "y", "z", "power", "energy", "mass", "speed", "surface"],
    "bubbles": ["t", "x", "y", "z", "radius", "weight"],
    "drops": ["t", "x", "y", "z", "speed", "solid", "weight"],
}
SURFACES = ("water", "deck", "cloth")


def collider_distance(colliders, x):
    """Signed distance of points x (n, 3) to the nearest collider of scene.json (as acgsim's
    ColliderShapes.sdf: positive in free space)."""
    best = np.full(len(x), np.inf)
    for c in colliders:
        a, b = np.asarray(c["a"], float), np.asarray(c["b"], float)
        q = x - a
        if c["kind"] == PLANE:
            d = q @ (b / np.linalg.norm(b))
        elif c["kind"] == TANK:
            room = b - np.abs(q)
            d = np.minimum(room[:, 0], room[:, 1])
            d = np.where(q[:, 2] < 0, np.minimum(d, room[:, 2]), d)
        elif c["kind"] == TUB:
            rho = np.hypot(q[:, 0], q[:, 1])
            t = c.get("thickness", 0.03)
            slope = (b[1] - b[0]) / b[2]
            cs = 1.0 / np.sqrt(1.0 + slope * slope)
            r_in = b[0] + slope * q[:, 2]
            wall = np.maximum.reduce([(r_in - rho) * cs, (rho - r_in - t) * cs, q[:, 2] - b[2]])
            floor = np.maximum(q[:, 2], rho - b[0] - t)
            d = np.minimum(wall, floor)
        else:
            continue
        best = np.minimum(best, d)
    return best


def surface_share(x_all, x, r):
    """How much each of the points x is at a surface (1) rather than inside the water (0), from how
    full the 3x3x3 cells of size 2r around it are (one particle per cell at rest density). The cells
    are hashed (sorted keys), so memory grows with the particles, not with how far apart the points are."""
    d = 2.0 * r
    lo = x.min(0) - 3.5 * d  # half a cell off: lattice points sit mid-cell
    hi = x.max(0) + 3.5 * d
    near = x_all[np.all((x_all >= lo) & (x_all <= hi), axis=1)]
    span = np.ceil((hi - lo) / d).astype(np.int64) + 3

    def key(c):
        return (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]

    cells, counts = np.unique(key(((near - lo) / d).astype(np.int64)), return_counts=True)
    own = ((x - lo) / d).astype(np.int64)
    total = np.zeros(len(x))
    for off in np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3):
        k = key(own + off)
        i = np.clip(np.searchsorted(cells, k), 0, len(cells) - 1)
        total += np.where(cells[i] == k, counts[i], 0)
    return np.clip((0.85 - total / 27.0) / 0.35, 0.0, 1.0)


def clusters(x, cell):
    """Labels 0..k-1 of points that fall in touching (26-connected) occupied cells."""
    idx = np.floor(x / cell).astype(np.int64)
    lo = idx.min(0)
    idx -= lo
    shape = idx.max(0) + 1
    if np.prod(shape) > 50_000_000:  # spread too thin for a dense grid: one cluster per cell
        return np.unique(idx, axis=0, return_inverse=True)[1].ravel()
    grid = np.zeros(shape, bool)
    grid[tuple(idx.T)] = True
    labels, _ = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    return labels[tuple(idx.T)] - 1


class Detector:
    """Walks through the frames once, keeping what is needed from the previous frame."""

    def __init__(self, meta, materials=None, rng=None):
        """materials: body name prefix -> material (render settings audio.materials)."""
        self.meta = meta
        self.r = meta["radius"]
        self.mass = WATER_DENSITY * (2 * self.r) ** 3  # one fluid particle
        self.colliders = meta["colliders"]
        self.rng = rng or np.random.default_rng(0)
        self.out = {k: [] for k in COLUMNS}
        self.out.update({"hits": [], "releases": [], "tears": [], "snaps": [], "slips": [], "clinks": []})
        self.materials = materials or {}
        self.prev = None
        self.times = []  # of the frames
        self.max_id = []  # (time, largest fluid id so far): what came out of an emitter when
        self.bodies = []  # per frame: (t, com (b, 3))
        self.cloth_energy = {}  # cloth index -> [(t, mean |v|^2)]
        self.pinned = {}  # cloth index -> [(t, positions of its pinned vertices)]

    # ------------------------------------------------------------------ per frame
    def add(self, frame, fr, ww=None):
        t = float(fr["time"])
        self.times.append(round(t, 6))
        ids = fr.get("fluid_id")
        if ids is None and fr.get("fluid_x") is not None:  # exports from before fluid_id: in order, none new
            ids = np.arange(len(fr["fluid_x"]), dtype=np.int64)
        if ids is not None and len(ids):
            self.max_id.append((t, int(ids.max())))
        if self.prev is not None:
            p = self.prev
            dt = t - p["t"]
            if dt > 0:
                self._water(p, fr, ids, t, dt)
                self._cloth_tears(p, fr, t)
        self._whitewater(ww, t)
        if "rigid_com" in fr:
            self.bodies.append((t, fr["rigid_com"].astype(np.float64), fr["rigid_R"].astype(np.float64)))
        self._cloth_state(fr, t)
        self.prev = {"t": t, "x": fr.get("fluid_x"), "v": fr.get("fluid_v"), "id": ids,
                     **{k: fr[k] for k in fr if k.startswith("cloth")}}

    def _water(self, p, fr, ids1, t, dt):
        """Impacts and the pour between the previous frame and this one."""
        if p["x"] is None or fr.get("fluid_x") is None or not len(p["x"]) or not len(fr["fluid_x"]):
            return
        ids0 = p["id"]
        if "fluid_id" not in fr and len(p["x"]) != len(fr["fluid_x"]):
            return  # an old export whose particles changed: they cannot be matched
        if len(ids0) == len(ids1) and np.array_equal(ids0, ids1):
            i0 = i1 = slice(None)
        else:  # particles were added or retired: match the ones in both frames (ids are sorted)
            pos = np.clip(np.searchsorted(ids1, ids0), 0, len(ids1) - 1)
            both = ids1[pos] == ids0
            i0, i1 = np.flatnonzero(both), pos[both]
        x0, v0 = p["x"][i0].astype(np.float64), p["v"][i0].astype(np.float64)
        x1, v1 = fr["fluid_x"][i1].astype(np.float64), fr["fluid_v"][i1].astype(np.float64)
        loss = 0.5 * ((v0 * v0).sum(1) - (v1 * v1).sum(1)) + G * (x0[:, 2] - x1[:, 2])  # J/kg
        push = np.linalg.norm(v1 - v0 + np.array([0.0, 0.0, G * dt]), axis=1) / dt  # beyond gravity
        hit = (loss / dt > IMPACT_RATE) & (push > IMPACT_ACCEL)
        if not hit.any():
            return
        xs = x1[hit]
        power = self.mass * loss[hit] / dt * surface_share(fr["fluid_x"], xs, self.r)
        keep = power > 0.0
        if not keep.any():
            return
        hit[np.flatnonzero(hit)[~keep]] = False
        xs, power = xs[keep], power[keep]
        speed = np.linalg.norm(v0[hit], axis=1)
        surface = self._surface(xs, fr)
        young = ids1[i1][hit] > self._id_before(t - POUR_WINDOW)
        tm = t - 0.5 * dt  # the energy went somewhere between the two frames
        if young.any():
            self.out["pour"].append(self._row(tm, dt, xs[young], power[young], speed[young], surface[young]))
        old = np.flatnonzero(~young)
        if len(old):
            lab = clusters(xs[old], CELL)
            for k in range(lab.max() + 1):
                sel = old[lab == k]
                self.out["impacts"].append(self._row(tm, dt, xs[sel], power[sel], speed[sel], surface[sel]))

    def _row(self, t, dt, xs, power, speed, surface):
        """One impact: power-weighted position and speed, total power, energy and mass, the surface most
        of the power went into."""
        w = power / power.sum()
        kinds = np.bincount(surface, weights=power, minlength=len(SURFACES))
        return [round(t, 6), *np.round(w @ xs, 4).tolist(), float(power.sum()), float(power.sum() * dt),
                self.mass * len(xs), round(float(w @ speed), 3), SURFACES[int(np.argmax(kinds))]]

    def _surface(self, xs, fr):
        """0 water, 1 deck (a collider within 2r), 2 cloth (within 2.5r)."""
        out = np.zeros(len(xs), np.int64)
        if self.colliders:
            out[collider_distance(self.colliders, xs) < 2.0 * self.r] = 1
        cloth = [fr[k] for k in fr if k.startswith("cloth") and k.endswith("_x")]
        if cloth:
            near = cKDTree(np.concatenate(cloth)).query(xs, distance_upper_bound=2.5 * self.r)[0]
            out[np.isfinite(near) & (out == 0)] = 2
        return out

    def _id_before(self, t):
        """Largest fluid id at time t: every particle with a larger id was emitted after it."""
        earlier = [m for tt, m in self.max_id if tt <= t]
        return earlier[-1] if earlier else (self.max_id[0][1] if self.max_id else -1)

    def _whitewater(self, ww, t):
        if ww is None or "born" not in ww:
            return
        born = int(ww["born"])
        if born:
            new = slice(len(ww["x"]) - born, len(ww["x"]))
            bubbles = np.flatnonzero(ww["kind"][new] == 2)
            if len(bubbles):
                keep, weight = self._sample(len(bubbles))
                for k in bubbles[keep]:
                    x = ww["x"][new][k]
                    self.out["bubbles"].append([round(t, 6), *np.round(x, 4).tolist(),
                                                float(BUBBLE_SCALE * ww["size"][new][k]), weight])
        n = len(ww.get("drops_speed", []))
        if n:
            keep, weight = self._sample(n)
            for k in keep:
                self.out["drops"].append([round(t, 6), *np.round(ww["drops_x"][k], 4).tolist(),
                                          float(ww["drops_speed"][k]), int(ww["drops_solid"][k]), weight])

    def _sample(self, n):
        if n <= SAMPLES:
            return np.arange(n), 1.0
        return np.sort(self.rng.choice(n, SAMPLES, replace=False)), n / SAMPLES

    def _cloth_tears(self, p, fr, t):
        for k in fr:
            if not (k.startswith("cloth") and k.endswith("_alive")) or k not in p:
                continue
            gone = p[k].astype(bool) & ~fr[k].astype(bool)
            if gone.any():
                ci = int(k[5:-6])
                tris = np.asarray(self.meta["cloths"][ci]["triangles"])[gone]
                x = fr[f"cloth{ci}_x"][tris].reshape(-1, 3).mean(0)
                last = self.out["tears"][-1] if self.out["tears"] else None
                if last and last["cloth"] == ci and t - last["t_end"] < 0.03:  # the same burst
                    last["count"] += int(gone.sum())
                    last["t_end"] = t
                else:
                    self.out["tears"].append({"t": t, "t_end": t, "cloth": ci, "x": np.round(x, 4).tolist(),
                                              "count": int(gone.sum())})

    def _cloth_state(self, fr, t):
        for ci, cm in enumerate(self.meta["cloths"]):
            x = fr.get(f"cloth{ci}_x")
            if x is None:
                continue
            v = fr.get(f"cloth{ci}_v")
            if v is not None:
                self.cloth_energy.setdefault(ci, []).append((t, float((v.astype(np.float64) ** 2).sum(1).mean()),
                                                             x.mean(0)))
            if cm.get("pinned"):
                self.pinned.setdefault(ci, []).append((t, x[np.asarray(cm["pinned"])].astype(np.float64)))

    # ------------------------------------------------------------------ after the last frame
    def finish(self, fluid_near=None):
        self._bodies(fluid_near)
        self._snaps()
        self._slips()
        for tear in self.out["tears"]:
            tear.pop("t_end")
        return {"radius": self.r, "fps": self.meta["fps"], "particle_mass": self.mass, "times": self.times,
                **{k: {"columns": COLUMNS[k], "rows": self.out[k]} for k in COLUMNS},
                **{k: self.out[k] for k in ("hits", "releases", "tears", "snaps", "slips", "clinks")},
                "flights": self.flights}

    def _bodies(self, fluid_near):
        self.flights = {}
        if len(self.bodies) < 3:
            return
        t = np.array([b[0] for b in self.bodies])
        com = np.stack([b[1] for b in self.bodies])  # (frames, bodies, 3)
        v = np.gradient(com, t, axis=0)
        a = np.gradient(v, t, axis=0)
        a[..., 2] += G
        for bi, body in enumerate(self.meta["rigids"]):
            speed = np.linalg.norm(v[:, bi], axis=1)
            self.flights[body["name"]] = {"t": np.round(t, 6).tolist(), "speed": np.round(speed, 3).tolist(),
                                          "x": np.round(com[:, bi], 4).tolist(),
                                          "material": material(body, self.materials)}
            acc = np.linalg.norm(a[:, bi], axis=1)
            peaks = [k for k in range(1, len(t) - 1)
                     if acc[k] > HIT_ACCEL and acc[k] >= acc[k - 1] and acc[k] > acc[k + 1]]
            for k in peaks:
                dv = float(np.linalg.norm(v[min(k + 1, len(t) - 1), bi] - v[max(k - 1, 0), bi]))
                if speed[max(k - 1, 0)] < 0.1 and speed[min(k + 1, len(t) - 1)] > 1.0:  # it was thrown
                    self.out["releases"].append({"t": round(float(t[k]), 6), "x": np.round(com[k, bi], 4).tolist(),
                                                 "body": body["name"], "speed": round(float(speed[k + 1]), 3)})
                    continue
                points = np.asarray(body.get("points", body["vertices"]), float)
                world = com[k, bi] + points @ self.bodies[k][2][bi].T
                if world[:, 2].min() < 0.015:
                    surface = "deck"
                elif fluid_near is not None and fluid_near(k, world):
                    surface = "water"
                else:
                    surface = "cloth"
                self.out["hits"].append({"t": round(float(t[k]), 6), "x": np.round(com[k, bi], 4).tolist(),
                                         "body": body["name"], "material": material(body, self.materials),
                                         "dv": round(dv, 3), "mass": self.body_mass(body), "surface": surface})

    def body_mass(self, body):
        """kg, from the particles' densities (scene.json) or the body's density."""
        n = len(body.get("points", body["vertices"]))
        density = body.get("particle_density") or [body.get("density", 500.0)] * n
        return round(float(np.sum(density)) * (2 * self.r) ** 3, 6)

    def _snaps(self):
        """Peaks of a cloth's mean |v|^2 above 9 (3 m/s) that fall below half within 50 ms: the snap is
        where it falls fastest (the rubber running into itself)."""
        for ci, series in self.cloth_energy.items():
            t = np.array([s[0] for s in series])
            e = np.array([s[1] for s in series])
            last = -np.inf
            for k in range(1, len(t) - 1):
                if e[k] < 9.0 or e[k] < e[k - 1] or e[k] < e[k + 1] or t[k] - last < 0.1:
                    continue
                after = np.flatnonzero((t > t[k]) & (t <= t[k] + 0.05))
                if len(after) and e[after].min() < 0.5 * e[k]:
                    span = np.r_[k, after[:np.argmin(e[after]) + 1]]
                    j = span[1:][np.argmin(np.diff(e[span]) / np.diff(t[span]))]
                    last = t[k]
                    self.out["snaps"].append({"t": round(float(t[j]), 6), "cloth": ci,
                                              "x": np.round(series[j][2], 4).tolist(), "energy": round(float(e[k]), 3)})

    def _slips(self):
        """A pinned vertex that moves off (over 0.4 m/s) after standing still for 0.3 s (a held pin does
        not move at all between frames) came loose after the last frame it stood still; where it then
        comes down on the deck, it clinks."""
        for ci, series in self.pinned.items():
            t = np.array([s[0] for s in series])
            x = np.stack([s[1] for s in series])  # (frames, pins, 3)
            if len(t) < 3:
                continue
            v = np.gradient(x, t, axis=0)
            for pin in range(x.shape[1]):
                speed = np.linalg.norm(v[:, pin], axis=1)
                moved = np.r_[False, np.linalg.norm(np.diff(x[:, pin], axis=0), axis=1) > 1e-5]
                for k in np.flatnonzero(speed > 0.4):
                    start = k
                    while start > 0 and moved[start]:
                        start -= 1
                    before = np.flatnonzero((t >= t[start] - 0.3) & (t <= t[start]))
                    if t[start] - t[before[0]] < 0.27 or moved[before].any():
                        continue  # moving (a scripted pin) rather than coming loose
                    self.out["slips"].append({"t": round(float(t[start]), 6), "cloth": ci,
                                              "x": np.round(x[start, pin], 4).tolist()})
                    down = np.flatnonzero((np.arange(len(t)) > k) & (x[:, pin, 2] < 0.02) & (v[:, pin, 2] < -0.5))
                    if len(down):
                        j = down[0]
                        self.out["clinks"].append({"t": round(float(t[j]), 6), "cloth": ci,
                                                   "x": np.round(x[j, pin], 4).tolist(),
                                                   "speed": round(float(-v[j, pin, 2]), 3)})
                    break


def material(body, materials):
    """What a rigid body sounds like when it hits something: as the scene says for its name (prefix),
    else guessed from its density (particle densities depend on the resolution, the body's not)."""
    for prefix, kind in materials.items():
        if body["name"].startswith(prefix):
            return kind
    density = body.get("density", 500.0)
    return "metal" if density > 2500.0 else "rubber" if density < 600.0 else "wood"


def detect(sim, frames=None, cfg=None, log=print):
    """Events of an exported simulation (see the module docstring); cfg: its render settings
    (render/blender/acgblend/settings.py resolve), for the whitewater's directory and the materials."""
    from acgsim.export import frame_files, load_frame, load_meta
    from render.blender.acgblend.settings import resolve

    sim = Path(sim)
    meta = load_meta(sim)
    cfg = cfg or resolve(meta.get("render", {}))
    files = frame_files(sim)
    frames = sorted(f for f in (frames or files) if f in files)
    ww_dir = sim / cfg["whitewater"]["dir"]
    det = Detector(meta, cfg["audio"]["materials"])
    t0 = time.perf_counter()
    for k, f in enumerate(frames):
        ww_file = ww_dir / f"{f:05d}.npz"
        det.add(f, load_frame(files[f]), load_frame(ww_file) if ww_file.exists() else None)
        if log and (k % 50 == 0 or k == len(frames) - 1):
            log(f"[events] frame {f} ({k + 1}/{len(frames)}), {time.perf_counter() - t0:.0f}s")

    def fluid_near(k, points):
        """Is there water at a body (points) in frame k? Read again for the few frames where a body hits
        something: all frames would not fit in memory."""
        fr = load_frame(files[frames[k]])
        x = fr.get("fluid_x")
        if x is None or not len(x):
            return False
        lo, hi = points.min(0) - 2 * det.r, points.max(0) + 2 * det.r
        inside = x[np.all((x >= lo) & (x <= hi), axis=1)]
        return len(inside) > 0 and cKDTree(points).query(inside, distance_upper_bound=2.0 * det.r)[0].min() < np.inf
    return det.finish(fluid_near)


def main():
    from acgsim.config import Stamp, digest, parse_frames
    from acgsim.export import frame_files, load_meta
    from render.blender.acgblend.settings import resolve

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sim")
    ap.add_argument("--frames", default=None, help="start:stop:step[,...] (default: all exported)")
    ap.add_argument("--look", nargs="*", default=[], help="look files, as for the renderer")
    ap.add_argument("--set", nargs="*", default=[], help="single render settings, as for the renderer")
    ap.add_argument("--force", action="store_true", help="detect again even if nothing changed")
    args = ap.parse_args()
    sim = Path(args.sim)
    meta = load_meta(sim)
    cfg = resolve(meta.get("render", {}), args.look, args.set)
    files = frame_files(sim)
    frames = sorted(f for f in (parse_frames(args.frames) if args.frames else files) if f in files)
    ww = sim / cfg["whitewater"]["dir"] / "params.json"
    out = sim / "audio" / "events.json"
    stats = [(f, files[f].stat().st_size, files[f].stat().st_mtime_ns) for f in frames]
    params = {"version": VERSION, "scene": digest({k: v for k, v in meta.items() if k != "render"}),  # not the looks
              "frames": [frames[0], frames[-1], len(frames)] if frames
              else [], "files": digest(stats), "whitewater": json.loads(ww.read_text())["hash"] if ww.exists() else None,
              "materials": cfg["audio"]["materials"],
              "detector": [IMPACT_RATE, IMPACT_ACCEL, CELL, POUR_WINDOW, HIT_ACCEL, SAMPLES]}
    stamp = Stamp(out.parent, params)
    if out.exists() and stamp.matches() and not args.force:
        print(f"[events] {out} is up to date")
        return
    events = detect(sim, frames, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(events))
    stamp.write()
    counts = {k: len(v["rows"]) if isinstance(v, dict) and "rows" in v else len(v) for k, v in events.items()
              if isinstance(v, (list, dict)) and k != "flights"}
    print(f"[events] {out}: {counts}")


if __name__ == "__main__":
    main()
