"""World: owns all particle state on the GPU and runs the unified substep loop.

One substep (dt = 1 / (fps * substeps)), following Macklin et al. 2014 ("Unified Particle Physics"):

    predict      v += dt g,  p = x + dt v                   (all dynamic particles)
    neighbours   hashed grid (counting sort) on p, gather per-particle data into sorted order
    iterate      contacts -> colliders -> fluid density -> cloth (coloured GS) -> user attachments
                 -> shell -> shape matching
    velocities   v = (p - x) / dt,  then vorticity confinement + XSPH on the fluid
    tearing      break overstretched cloth edges
    commit       x = p; fluid that left the domain is retired

Particle layout: [cloth vertices | rigid particles | fluid particles | free slots for emitters].
"""

import dataclasses
import time
from contextlib import contextmanager

import numpy as np
import taichi as ti

from .core.grid import NeighborGrid
from .physics.cloth import ClothSolver
from .physics.colliders import Colliders, ColliderShapes
from .physics.contact import ContactSolver
from .physics.fluid import FluidSolver
from .physics.rigid import RigidSolver
from .physics.thin_shell import ShellContact
from .scene import CLOTH, FLUID, INACTIVE, RIGID, WATER_DENSITY, Emitter, Event, Scene

MAX_ATTACHED = 4096                    # particles the user can drag at once
STATE_FIELDS = ("x", "v", "p", "w", "phase", "group", "rest", "active")


def vertex_areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, np.float64)
    t = np.asarray(triangles, np.int64)
    area = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    out = np.zeros(len(v))
    for k in range(3):
        np.add.at(out, t[:, k], area / 3.0)
    return out


def plane_basis(d: np.ndarray):
    """Two unit vectors spanning the plane perpendicular to the unit vector d."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


@ti.data_oriented
class World:
    def __init__(self, scene: Scene):
        prm = scene.params
        self.scene = scene
        self.params = prm
        self.radius = float(prm.radius)
        self.spacing = 2.0 * self.radius
        self.dt = 1.0 / (prm.fps * prm.substeps)
        self.gravity = ti.math.vec3(*prm.gravity)
        self.max_speed = float(prm.max_speed)
        self.damping = float(prm.damping)
        self.m_fluid = WATER_DENSITY * self.spacing ** 3  # kg; the solver's unit of mass

        # ---- gather the initial state of every object on the host
        xs, vs, ws, phases, groups = [], [], [], [], []
        self.cloth_offsets, self.rigid_offsets = [], []
        off = 0
        for ci, cloth in enumerate(scene.cloths):
            X = np.asarray(cloth.vertices, np.float64)
            m_v = cloth.areal_density * vertex_areas(X, cloth.triangles)
            xs.append(X)
            vs.append(np.zeros_like(X))
            ws.append(np.minimum(self.m_fluid / np.maximum(m_v, 1e-12), cloth.max_inv_mass))
            phases.append(np.full(len(X), CLOTH))
            groups.append(np.full(len(X), ci))
            self.cloth_offsets.append(off)
            off += len(X)
        for bi, body in enumerate(scene.rigids):
            q = np.asarray(body.local_points, np.float64)  # centred at the centre of mass
            dens = body.densities()
            if np.abs(np.average(q, axis=0, weights=dens)).max() > 1e-9 * max(np.ptp(q), 1e-12):
                raise ValueError(f"{body.name}: local_points must be centred at the centre of mass")
            rq = q @ np.asarray(body.rotation, np.float64).T
            xs.append(np.asarray(body.position, float) + rq)
            vs.append(np.asarray(body.velocity, float) + np.cross(np.asarray(body.angular_velocity, float), rq))
            ws.append(WATER_DENSITY / dens)
            phases.append(np.full(len(q), RIGID))
            groups.append(np.full(len(q), bi))
            self.rigid_offsets.append(off)
            off += len(q)
        for pts, vel in zip(scene.fluid_blocks, scene.fluid_velocities):
            xs.append(pts)
            vs.append(vel)
            ws.append(np.ones(len(pts)))
            phases.append(np.full(len(pts), FLUID))
            groups.append(np.full(len(pts), -1))
            off += len(pts)
        self.n = off
        self.capacity = max(1, off + int(scene.extra_fluid_capacity))
        cap = self.capacity

        def pad(arrs, width, dtype, fill=0):
            out = np.full((cap,) + ((width,) if width else ()), fill, dtype=dtype)
            if arrs:
                cat = np.concatenate(arrs)
                out[: len(cat)] = cat
            return out

        # w_free: inverse masses without pins / holds, used when particles are released later
        self.w_free = pad(ws, 0, np.float32)
        w0 = self.w_free.copy()
        for cloth, coff in zip(scene.cloths, self.cloth_offsets):
            w0[coff + np.asarray(cloth.pinned, np.int64)] = 0.0
        x0 = pad(xs, 3, np.float32)

        # ---- particle state (original order)
        self.x = ti.Vector.field(3, float, shape=cap)
        self.v = ti.Vector.field(3, float, shape=cap)
        self.p = ti.Vector.field(3, float, shape=cap)
        self.w = ti.field(float, shape=cap)
        self.phase = ti.field(ti.i32, shape=cap)
        self.group = ti.field(ti.i32, shape=cap)
        self.rest = ti.Vector.field(3, float, shape=cap)
        self.active = ti.field(ti.i32, shape=cap)
        self.dp = ti.Vector.field(3, float, shape=cap)
        self.dcount = ti.field(ti.i32, shape=cap)
        self.n_particles = ti.field(ti.i32, shape=())
        # ---- copies in cell order (filled by NeighborGrid.gather)
        self.ps = ti.Vector.field(3, float, shape=cap)
        self.xs = ti.Vector.field(3, float, shape=cap)
        self.vs = ti.Vector.field(3, float, shape=cap)
        self.rest_s = ti.Vector.field(3, float, shape=cap)
        self.w_s = ti.field(float, shape=cap)
        self.phase_s = ti.field(ti.i32, shape=cap)
        self.group_s = ti.field(ti.i32, shape=cap)

        self.x.from_numpy(x0)
        self.p.from_numpy(x0)
        self.rest.from_numpy(x0)
        self.v.from_numpy(pad(vs, 3, np.float32))
        self.w.from_numpy(w0)
        self.phase.from_numpy(pad(phases, 0, np.int32, fill=FLUID))
        self.group.from_numpy(pad(groups, 0, np.int32, fill=-1))
        self.active.fill(1)
        self.n_particles[None] = self.n
        self.domain_lo = ti.math.vec3(*prm.domain_min)
        self.domain_hi = ti.math.vec3(*prm.domain_max)
        # ---- user attachments (interactive dragging): particle att_idx[k] is pulled to att_target[k]
        self.att_idx = ti.field(ti.i32, shape=MAX_ATTACHED)
        self.att_target = ti.Vector.field(3, float, shape=MAX_ATTACHED)
        self.n_attached = 0
        self.pick_t = ti.field(float, shape=())
        self.pick_i = ti.field(ti.i32, shape=())

        # ---- solvers
        self.grid = NeighborGrid(cap, 4.0 * self.radius)
        self.collider_shapes = ColliderShapes(scene.colliders)  # the fluid's wall density uses them too
        has_fluid = bool(scene.fluid_blocks) or bool(scene.emitters)
        self.fluid = FluidSolver(self) if has_fluid else None
        self.contacts = ContactSolver(self) if (scene.cloths or scene.rigids) else None
        self.colliders = Colliders(self, self.collider_shapes)
        self.cloth = ClothSolver(self, scene.cloths, self.cloth_offsets) if scene.cloths else None
        self.rigid = RigidSolver(self, scene.rigids, self.rigid_offsets) if scene.rigids else None
        self.shell = (ShellContact(self, self.cloth)
                      if self.cloth is not None and (has_fluid or scene.rigids) else None)
        if self.contacts is not None:
            self.contacts.skip_shell_pairs = self.shell is not None

        # ---- time line: scripted events, emitters and bodies that are dropped in later
        self.time = 0.0
        self.frame = 0
        self._emit_acc = [0.0] * len(scene.emitters)
        discs = [em.disc(self.spacing) for em in scene.emitters]
        starts = np.cumsum([0] + [len(dsc) for dsc in discs])
        self._discs = [(int(a), len(dsc)) for a, dsc in zip(starts, discs)]  # (start, count) in emit_disc
        self.emit_disc = ti.Vector.field(2, float, shape=max(1, int(starts[-1])))
        if discs:
            self.emit_disc.from_numpy(np.concatenate(discs).astype(np.float32))
        self._pin_targets = {}  # cloth index -> last uploaded pin positions
        self.events = list(scene.events)
        for bi, (body, boff) in enumerate(zip(scene.rigids, self.rigid_offsets)):
            if body.release_time > 0.0:
                self.set_inverse_mass(np.arange(boff, boff + len(body.local_points)), 0.0)
                self.events.append(Event(body.release_time, lambda wd, bi=bi: wd.release_body(bi)))
        self.events.sort(key=lambda e: e.time)
        self.timings = None  # set to {} to collect per-stage times (scripts/bench.py)

    # ================================================================== stepping
    def step_frame(self):
        for _ in range(self.params.substeps):
            self.substep()
        self.frame += 1

    def substep(self):
        dt = self.dt
        self._run_events()
        self._emit(dt)
        self._move_pins(self.time + dt)

        with self._stage("neighbour grid"):
            settling = self.time < self.params.settle_time
            self._predict(dt, self.params.settle_damping if settling else self.damping)
            self.grid.build(self.p, self.n, self.active)
            self._gather()
            if self.cloth is not None:
                self.cloth.begin_substep()
            if self.fluid is not None:
                self.fluid.compute_psi()

        for _ in range(self.params.iterations):
            if self.contacts is not None:
                with self._stage("contacts"):
                    self.contacts.solve()
            with self._stage("colliders"):
                self.colliders.solve()
            if self.fluid is not None:
                with self._stage("fluid density"):
                    self.fluid.solve_density(self._tension())
            if self.cloth is not None:
                with self._stage("cloth"):
                    self.cloth.solve(dt)
            if self.n_attached:
                self._pull_attached(self.n_attached)
            if self.shell is not None:
                with self._stage("cloth triangle contact"):
                    self.shell.solve()
            if self.rigid is not None:
                with self._stage("shape matching"):
                    self.rigid.project()
        with self._stage("cloth triangle contact"):
            if self.shell is not None:  # final pass: nothing may end a substep inside the sheet
                self.shell.solve()
                self.shell.dry(dt)
        with self._stage("colliders"):
            self.colliders.solve()

        with self._stage("velocity update"):
            self._update_velocity(dt)
            if self.fluid is not None:
                self.fluid.post_velocity(dt)
            if self.cloth is not None:
                self.cloth.tear()
            self._commit()
        self.time += dt

    def _tension(self) -> float:
        """Share of the fluid's cohesion and adhesion: ramped in over the settle phase."""
        settle = self.params.settle_time
        return 1.0 if settle <= 0.0 else min(self.time / settle, 1.0)

    @contextmanager
    def _stage(self, name):
        """Accumulate GPU-synchronised wall time per solver stage when self.timings is a dict."""
        if self.timings is None:
            yield
            return
        ti.sync()
        t0 = time.perf_counter()
        yield
        ti.sync()
        self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - t0

    # ================================================================== scripted control
    def _run_events(self):
        for ev in self.events:
            if not ev.done and self.time >= ev.time:
                ev.action(self)
                ev.done = True

    def _emit(self, dt):
        """Emitters add layers of fluid as the flow advances; every layer is spawned on the GPU from the
        emitter's lattice disc, so no host arrays are copied (a kernel call with them waits for the GPU).
        A moving nozzle passes its own velocity on to the water it pours."""
        for k, em in enumerate(self.scene.emitters):
            if not (em.start <= self.time < em.stop):
                continue
            c, d, speed = em.pose(self.time)
            if speed <= 0.0:
                continue
            velocity = speed * d + (em.pose(self.time + dt)[0] - c) / dt
            self._emit_acc[k] += speed * dt
            layer = Emitter.LAYER * self.spacing
            u, v = plane_basis(d)
            kick = speed * np.tan(np.radians(em.spread_deg)) / 2.0
            fan = speed / em.dome if em.dome > 0.0 else 0.0
            start, count = self._discs[k]
            while self._emit_acc[k] >= layer:
                self._emit_acc[k] -= layer
                m = min(count, self.capacity - self.n)
                if m <= 0:
                    return
                p = c + d * self._emit_acc[k]  # the layer has already moved this far out of the nozzle
                self._spawn_layer(start, m, self.n, ti.math.vec3(*p), ti.math.vec3(*velocity), ti.math.vec3(*u),
                                  ti.math.vec3(*v), kick, fan)
                self.n += m

    def _move_pins(self, t):
        """Kinematic pins: pinned cloth vertices follow a scripted path (they have zero inverse mass).
        Targets are uploaded only when they change: a kernel call with host arrays waits for the GPU."""
        for ci, (cloth, off) in enumerate(zip(self.scene.cloths, self.cloth_offsets)):
            if cloth.pin_motion is None or len(cloth.pinned) == 0:
                continue
            pos = np.ascontiguousarray(cloth.pin_motion(t), np.float32)
            if ci in self._pin_targets and np.array_equal(pos, self._pin_targets[ci]):
                continue
            self._pin_targets[ci] = pos
            idx = np.ascontiguousarray(np.asarray(cloth.pinned, np.int64) + off, np.int32)
            self._set_pinned_positions(idx, pos, len(idx))

    def set_inverse_mass(self, indices, values=None):
        """Pin / hold (values=0) or release (values=None -> free inverse mass) particles."""
        idx = np.asarray(indices, np.int64)
        vals = self.w_free[idx] if values is None else np.broadcast_to(np.asarray(values, np.float32), idx.shape)
        w = self.w.to_numpy()
        w[idx] = vals
        self.w.from_numpy(w)

    def release_body(self, body_index: int):
        """Event helper: a held rigid body starts moving with its initial (launch) velocity.

        Lever arms are taken from the centre of mass (R q_i), so a body of several materials gets
        exactly the linear velocity it was launched with, and the angular velocity about its centre.
        """
        body = self.scene.rigids[body_index]
        off = self.rigid_offsets[body_index]
        idx = np.arange(off, off + len(body.local_points))
        self.set_inverse_mass(idx)
        R = self.rigid.R.to_numpy()[body_index]
        r = self.rigid.rq.to_numpy()[idx] @ R.T
        v = self.v.to_numpy()
        v[idx] = np.asarray(body.velocity, np.float32) + np.cross(np.asarray(body.angular_velocity, np.float32), r)
        self.v.from_numpy(v)

    def throw_body(self, body_index: int, position, velocity):
        """Interactive helper: put a rigid body (current orientation) at `position` moving with `velocity`."""
        body = self.scene.rigids[body_index]
        off = self.rigid_offsets[body_index]
        idx = np.arange(off, off + len(body.local_points))
        self.set_inverse_mass(idx)
        R = self.rigid.R.to_numpy()[body_index]
        x, v = self.x.to_numpy(), self.v.to_numpy()
        x[idx] = np.asarray(position, np.float32) + self.rigid.rq.to_numpy()[idx] @ R.T
        v[idx] = velocity
        self.x.from_numpy(x)
        self.v.from_numpy(v)

    def toggle_emitters(self):
        """Interactive helper: start emitters that are idle, stop the ones that are pouring."""
        for em in self.scene.emitters:
            if em.start <= self.time < em.stop:
                em.stop = self.time
            else:
                em.start, em.stop = self.time, 1e9

    def attach(self, indices, targets):
        """Pull particles towards targets in every solver iteration (mouse dragging); detach() ends it."""
        n = min(len(indices), MAX_ATTACHED)
        idx = np.zeros(MAX_ATTACHED, np.int32)
        tgt = np.zeros((MAX_ATTACHED, 3), np.float32)
        idx[:n] = np.asarray(indices)[:n]
        tgt[:n] = np.asarray(targets)[:n]
        self.att_idx.from_numpy(idx)
        self.att_target.from_numpy(tgt)
        self.n_attached = n

    def detach(self):
        self.n_attached = 0

    def pick(self, origin, direction, radius: float, phase: int = -1) -> int:
        """First particle (optionally of one phase) within `radius` of a ray, or -1."""
        self._pick(ti.math.vec3(*origin), ti.math.vec3(*direction), radius, phase)
        return int(self.pick_i[None])

    def save_state(self) -> dict:
        """Everything needed to rewind the simulation with load_state (e.g. reset in the live viewer)."""
        st = {name: getattr(self, name).to_numpy() for name in STATE_FIELDS}
        if self.cloth is not None:
            st["c_alive"] = self.cloth.c_alive.to_numpy()
        if self.rigid is not None:
            st["com"], st["R"] = self.rigid.transforms()
        if self.shell is not None:
            st["wet"] = self.shell.wet.to_numpy()
        st["host"] = (self.time, self.frame, self.n, list(self._emit_acc),
                      [e.done for e in self.events], [(e.start, e.stop) for e in self.scene.emitters])
        return st

    def load_state(self, st: dict):
        for name in STATE_FIELDS:
            getattr(self, name).from_numpy(st[name])
        if self.cloth is not None:
            self.cloth.c_alive.from_numpy(st["c_alive"])
        if self.rigid is not None:
            self.rigid.com.from_numpy(st["com"])
            self.rigid.R.from_numpy(st["R"])
        if self.shell is not None:
            self.shell.wet.from_numpy(st["wet"])
        self.time, self.frame, self.n, acc, done, spans = st["host"]
        self._emit_acc = list(acc)
        for e, d in zip(self.events, done):
            e.done = d
        for em, (a, b) in zip(self.scene.emitters, spans):
            em.start, em.stop = a, b
        self.n_particles[None] = self.n
        self._pin_targets.clear()
        self.detach()

    def release_pins(self, cloth_index: int, pins):
        """Event helper: let some pinned vertices of a cloth fall free (`pins` index cloth.pinned).

        Released vertices get their free inverse mass back; the pin driver and the long-range
        attachments only act on vertices whose inverse mass is zero, so nothing else changes.
        """
        cloth = self.scene.cloths[cloth_index]
        verts = np.asarray(cloth.pinned, np.int64)[np.asarray(pins, np.int64)]
        self.set_inverse_mass(verts + self.cloth_offsets[cloth_index])

    # ================================================================== kernels
    @ti.kernel
    def _pull_attached(self, m: ti.i32):
        for k in range(m):
            i = self.att_idx[k]
            self.p[i] += 0.5 * (self.att_target[k] - self.p[i])

    @ti.kernel
    def _pick(self, o: ti.math.vec3, d: ti.math.vec3, radius: float, phase: ti.i32):
        self.pick_t[None] = 1e30
        self.pick_i[None] = -1
        for i in range(self.n_particles[None]):
            ph = self.phase[i]
            if ph != INACTIVE and (phase < 0 or ph == phase):
                t = (self.x[i] - o).dot(d)
                if t > 0.0 and (self.x[i] - o - t * d).norm_sqr() < radius * radius:
                    ti.atomic_min(self.pick_t[None], t)
        for i in range(self.n_particles[None]):
            ph = self.phase[i]
            if ph != INACTIVE and (phase < 0 or ph == phase):
                t = (self.x[i] - o).dot(d)
                if t == self.pick_t[None] and (self.x[i] - o - t * d).norm_sqr() < radius * radius:
                    ti.atomic_max(self.pick_i[None], i)

    @ti.kernel
    def _set_pinned_positions(self, idx: ti.types.ndarray(), pos: ti.types.ndarray(), m: ti.i32):
        for k in range(m):
            i = idx[k]
            if self.w[i] == 0.0:
                self.x[i] = ti.Vector([pos[k, 0], pos[k, 1], pos[k, 2]])

    @ti.kernel
    def _predict(self, dt: float, damping: float):
        damp = ti.exp(-damping * dt)
        for i in range(self.n_particles[None]):
            if self.w[i] > 0.0:
                vel = (self.v[i] + dt * self.gravity) * damp
                speed = vel.norm()
                if speed > self.max_speed:
                    vel *= self.max_speed / speed
                self.v[i] = vel
                self.p[i] = self.x[i] + dt * vel
            else:
                self.p[i] = self.x[i]

    @ti.kernel
    def _gather(self):
        """Copy the per-particle data the neighbour loops read into sorted (bucket) order."""
        for k in range(self.n_particles[None]):
            i = self.grid.sorted_id[k]
            self.ps[k] = self.p[i]
            self.xs[k] = self.x[i]
            self.w_s[k] = self.w[i]
            self.phase_s[k] = self.phase[i]
            self.group_s[k] = self.group[i]
            self.rest_s[k] = self.rest[i]

    @ti.kernel
    def _update_velocity(self, dt: float):
        for i in range(self.n_particles[None]):
            if self.w[i] > 0.0:
                self.v[i] = (self.p[i] - self.x[i]) / dt
            else:
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _commit(self):
        """x = p. Fluid that left the simulation domain is frozen and removed from the neighbour search."""
        for i in range(self.n_particles[None]):
            x = self.p[i]
            self.x[i] = x
            if self.phase[i] == FLUID and ((x < self.domain_lo).any() or (x > self.domain_hi).any()):
                self.phase[i] = INACTIVE
                self.active[i] = 0
                self.w[i] = 0.0
                self.v[i] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _spawn_layer(self, start: ti.i32, m: ti.i32, first: ti.i32, c: ti.math.vec3, vel: ti.math.vec3,
                     u: ti.math.vec3, v: ti.math.vec3, kick: float, fan: float):
        """One emitter layer: the nozzle's lattice disc in the plane (u, v) at c, all moving at vel (a
        shower adds a random sideways kick, a domed rose spreads its jets out at fan times their offset)."""
        for k in range(m):
            i = first + k
            off = self.emit_disc[start + k]
            side = off[0] * u + off[1] * v
            pos = c + side
            self.x[i] = pos
            self.p[i] = pos
            self.rest[i] = pos
            self.v[i] = vel + fan * side + kick * (ti.randn() * u + ti.randn() * v)
            self.w[i] = 1.0
            self.phase[i] = FLUID
            self.group[i] = -1
            self.active[i] = 1
        self.n_particles[None] = first + m

    # ================================================================== export
    def export_frame(self) -> dict:
        """State of the current frame for rendering and post-processing (acgsim/export.py).

        fluid_id is the particle index of every exported water particle: it stays the same for the
        whole run (particles are never reordered), so post-processing can follow particles across
        frames even though retired ones drop out. Velocities are stored as float16 (3 digits).
        """
        n = self.n
        x = self.x.to_numpy()[:n]
        v = self.v.to_numpy()[:n]
        ph = self.phase.to_numpy()[:n]
        out = {"time": np.float64(self.time), "frame": np.int64(self.frame)}
        fl = ph == FLUID
        out["fluid_x"] = x[fl].astype(np.float32)
        out["fluid_v"] = v[fl].astype(np.float16)
        out["fluid_id"] = np.nonzero(fl)[0].astype(np.int32)
        if self.cloth is not None:
            alive = self.cloth.alive_triangles()
            wet = self.shell.wetness() if self.shell is not None else None
            first = self.cloth.cloth_ranges[0][0]
            for ci, (voff, nv, toff, nt) in enumerate(self.cloth.cloth_ranges):
                out[f"cloth{ci}_x"] = x[voff:voff + nv].astype(np.float32)
                out[f"cloth{ci}_v"] = v[voff:voff + nv].astype(np.float16)
                out[f"cloth{ci}_alive"] = alive[toff:toff + nt]
                if wet is not None:
                    out[f"cloth{ci}_wet"] = wet[voff - first:voff - first + nv].astype(np.float32)
        if self.rigid is not None:
            com, R = self.rigid.transforms()
            out["rigid_com"] = com.astype(np.float32)
            out["rigid_R"] = R.astype(np.float32)
        return out

    def static_metadata(self) -> dict:
        """Everything about the scene that does not change per frame (written to <sim>/scene.json)."""

        def coords(a):  # micrometre precision is plenty and keeps the JSON small
            return np.round(np.asarray(a, np.float64), 6).tolist()

        meta = {
            "name": self.scene.name,
            "radius": self.radius,
            "fps": self.params.fps,
            "substeps": self.params.substeps,
            "params": dataclasses.asdict(self.params),  # what the frames were simulated with
            "domain": {"min": list(self.params.domain_min), "max": list(self.params.domain_max)},
            "cloths": [{"name": c.name, "triangles": np.asarray(c.triangles).tolist(), "vertices": coords(c.vertices),
                        "pre_tension": c.pre_tension, "pinned": np.asarray(c.pinned).tolist()}
                       for c in self.scene.cloths],
            "rigids": [],
            "colliders": [{"name": c.name, "kind": c.kind, "a": list(c.a), "b": list(c.b), "friction": c.friction,
                           "thickness": c.thickness} for c in self.scene.colliders],
            "render": self.scene.render,
        }
        for body in self.scene.rigids:
            meta["rigids"].append({
                "name": body.name,
                "vertices": np.asarray(body.mesh_vertices).tolist(),
                "triangles": np.asarray(body.mesh_triangles).tolist(),
                "density": body.density,
                "points": coords(body.local_points),           # particles in the body frame
                "particle_density": np.round(body.densities(), 3).tolist(),
                "model": body.render_model,
            })
            if body.material:  # only then: scene.json of scenes without stays as it was
                meta["rigids"][-1]["material"] = body.material
        return meta
