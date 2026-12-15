"""Manual controls for the backyard. The original film scene and solver stay unchanged."""

import math

import numpy as np
import taichi as ti

from acgsim.geometry.shapes import rigid_from_model, rotation_matrix
from acgsim.scene import FLUID
from acgsim.world import World
from scenes import backyard as yard


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def limit(delta, maximum):
    return delta * min(1.0, maximum / max(np.linalg.norm(delta), 1e-9))


def look_at(eye, target):
    forward = unit(target - eye)
    right = unit(np.cross(forward, (0, 0, 1)))
    view = np.eye(4)
    view[:3, :3] = [right, np.cross(right, forward), -forward]
    view[:3, 3] = -view[:3, :3] @ eye
    return view


class Camera:
    # Original composition, overhead, low three-quarter view, pool close-up.
    VIEWS = (
        (0.26, 0.65, 2.97, 0.705),
        (0.02, 1.32, 2.66, 0.63),
        (-0.48, 0.39, 2.96, 0.65),
        (0.18, 0.93, 1.69, 0.49),
    )

    def __init__(self):
        self.reset()

    def reset(self, preset=0):
        self.preset = preset % len(self.VIEWS)
        self.yaw, self.pitch, self.distance, height = self.VIEWS[self.preset]
        self.target = np.array([-0.03, 0.015, height])
        self.fov = 38.0

    def update(self, size):
        self.size = np.array(size, float)
        self.pitch = np.clip(self.pitch, 0.21, 1.4)
        self.distance = np.clip(self.distance, 1.45, 4.8)
        c = math.cos(self.pitch)
        self.eye = self.target + self.distance * np.array(
            [c * math.sin(self.yaw), -c * math.cos(self.yaw), math.sin(self.pitch)]
        )
        self.view = look_at(self.eye, self.target)
        f = 1.0 / math.tan(math.radians(self.fov) / 2)
        n, z = 0.035, 26.0
        self.proj = np.array(
            [
                [f * size[1] / size[0], 0, 0, 0],
                [0, f, 0, 0],
                [0, 0, (z + n) / (n - z), 2 * n * z / (n - z)],
                [0, 0, -1.0, 0],
            ]
        )
        self.vp = self.proj @ self.view

    def ray(self, pixel):
        x, y = np.array(pixel) / self.size
        d = self.view[:3, :3].T @ np.array(
            [(2 * x - 1) / self.proj[0, 0], (1 - 2 * y) / self.proj[1, 1], -1.0]
        )
        return self.eye, unit(d)

    def screen(self, point):
        p = self.vp @ np.append(point, 1.0)
        return (p[:2] / p[3] * (0.5, -0.5) + 0.5) * self.size


def on_plane(ray, point, normal):
    o, d = ray
    denom = d @ normal
    if abs(denom) < 1.0e-6:
        return None
    depth = ((point - o) @ normal) / denom
    return o + d * depth if depth > 0 else None


class HandCan:
    """A kinematic prop. Both the drawn mesh and moving emitter pivot about the handle."""

    def __init__(self):
        self.grip = np.array([0.53, 0.24, 1.41])
        self.target = self.grip.copy()
        self.angle = yard.READY_TILT
        self.start = 0.0
        self.span = 1.0
        self.a = self.b = self.nozzle()
        self.latched = False

    def rotation(self):
        return rotation_matrix((0, 0, 1), -62) @ rotation_matrix((1, 0, 0), self.angle)

    def matrix(self):
        m = np.eye(4)
        m[:3, :3] = yard.CAN_SCALE * self.rotation()
        m[:3, 3] = self.grip - m[:3, :3] @ yard.GRIP
        return m

    def nozzle(self):
        frac = (self.angle - yard.FLOW_TILT) / (yard.POUR_TILT - yard.FLOW_TILT)
        m = self.matrix()
        return (
            (m @ np.append(yard.ROSE_FACE, 1.0))[:3],
            unit(m[:3, :3] @ yard.ROSE_AXIS),
            yard.FLOW_SPEED * math.sqrt(np.clip(frac, 0, 1)),
        )

    def advance(self, t, dt, pouring, height):
        self.start, self.span, self.a = t, dt, self.b
        self.target[2] += height * dt * 0.48
        self.target[:] = np.clip(self.target, (-0.46, -0.35, 1.30), (1.03, 0.8, 1.68))
        self.grip += limit((self.target - self.grip) * (1.0 - math.exp(-20.0 * dt)), dt * 1.6)
        target = yard.POUR_TILT if pouring else yard.READY_TILT
        self.angle += np.clip(target - self.angle, -140 * dt, 115 * dt)
        self.b = self.nozzle()

    def pose(self, t):
        # World._emit differences consecutive substep positions for the nozzle velocity.
        u = min(1.0, max(0.0, (t - self.start) / self.span))
        return tuple(a + u * (b - a) for a, b in zip(self.a, self.b))


@ti.kernel
def _add_water(w: ti.template(), pos: ti.types.ndarray(), first: ti.i32, count: ti.i32):
    for k in range(count):
        i = first + k
        x = ti.Vector([pos[k, 0], pos[k, 1], pos[k, 2]])
        w.x[i], w.p[i], w.rest[i] = x, x, x
        w.v[i] = ti.Vector([0.0, 0.0, -0.4])
        w.phase[i], w.group[i], w.active[i], w.w[i] = FLUID, -1, 1, 1.0
    w.n_particles[None] = first + count


# Three little pedestals keep the ducks close enough to grab before release.
PERCHES = [(-1.16, -0.03, 0.43), (-0.955, 0.135, 0.51), (-0.755, 0.29, 0.59)]


def make_scene(radius, duck_size):
    sc = yard.build(radius=radius, release=False, n_ducks=0)
    for k, (x, y, h) in enumerate(PERCHES):
        duck = rigid_from_model(
            yard.DUCK,
            duck_size,
            2 * radius,
            250.0,
            (x, y, h),
            rotation=rotation_matrix((0, 0, 1), [42, 28, 51][k]),
            root=yard.ROOT,
            name=f"duck{k}",
        )
        duck.position = (x, y, h - duck.mesh_vertices[:, 2].min() + 0.001)
        sc.add_rigid(duck)
    sc.emitters[0].start = 0.0
    sc.emitters[0].stop = 1.0e9
    sc.render["props"] = []
    return sc


class Garden:
    def __init__(self, radius=0.006, duck_size=0.155):
        self.can = HandCan()
        scene = make_scene(radius, duck_size)
        scene.emitters[0].motion = self.can.pose
        self.world = w = World(scene)
        self.first = w.n
        self.pins = np.asarray(scene.cloths[0].pinned)
        self.faces = scene.cloths[0].triangles.astype("i4")
        self.ncloth = len(scene.cloths[0].vertices)
        self.ducks = [np.arange(i, i + n) for i, n in w.rigid.ranges]
        w.set_inverse_mass(np.concatenate(self.ducks), 0.0)
        # Finish the pin gathering before the first displayed frame. No auto-pour or auto-drop.
        for _ in range(60):
            w.step_frame()
        self.initial = w.save_state()
        self.reset()

    def reset(self):
        w = self.world
        w.load_state(self.initial)
        self.can = HandCan()
        w.scene.emitters[0].motion = self.can.pose
        self.drag = None
        self.corner = np.ones(4, bool)
        self.parked = np.ones(3, bool)
        self.next_duck = 0
        self.cut_at = None
        self.last_ball = -1.0
        self.mesh_faces = self.faces
        self.refresh()

    def refresh(self):
        w = self.world
        self.x = w.x.to_numpy()[: w.n]
        self.centres, self.rotations = w.rigid.transforms()
        self.wetness = w.shell.wetness()
        fluid = self.x[self.first :]
        self.water = fluid[
            (np.abs(fluid[:, :2]) < 2.395).all(axis=1) & (fluid[:, 2] > -0.01) & (fluid[:, 2] < 2.0)
        ]

    @property
    def litres_left(self):
        w = self.world
        return (w.capacity - w.n) * 1000.0 * w.spacing**3

    def tick(self, pouring=False, height=0):
        w = self.world
        dt = 1.0 / w.params.fps
        if w.n == w.capacity:
            self.can.latched = False
        self.can.advance(w.time, dt, (pouring or self.can.latched) and w.n < w.capacity, height)
        if self.drag and self.drag["kind"] != "can":
            grab = self.drag
            delta = limit(grab["target"] - grab["point"], (2.1 if grab["shelf"] else 1.35) * dt)
            grab["point"] += delta
            grab["velocity"] = 0.65 * grab["velocity"] + 0.35 * delta / dt
            w.attach(grab["ids"], grab["point"] + grab["offsets"])
        w.step_frame()
        self.refresh()

    def drop(self, aim, index=None):
        if self.drag:
            self.release()
        w = self.world
        if index is None:
            index = next((i for i, p in enumerate(self.parked) if p), self.next_duck)
        self.next_duck = (index + 1) % 3
        self.parked[index] = False
        p = np.array([*np.clip(aim, -0.38, 0.38), 1.08])
        w.throw_body(index, p, (0.0, 0.0, -0.2))
        w.rigid.com[index] = p.tolist()
        self.refresh()

    def splash(self, aim):
        w = self.world
        if w.time - self.last_ball < 0.45:
            return False
        radius = 0.093
        q = np.arange(-int(radius / w.spacing), int(radius / w.spacing) + 1) * w.spacing
        pts = np.stack(np.meshgrid(q, q, q), axis=-1).reshape(-1, 3)
        pts = pts[(pts * pts).sum(1) < radius**2]
        if len(pts) > w.capacity - w.n:
            return False
        pts += np.array([*np.clip(aim, -0.43, 0.43), 1.08])
        _add_water(w, np.ascontiguousarray(pts, np.float32), w.n, len(pts))
        w.n += len(pts)
        self.last_ball = w.time
        self.refresh()
        return True

    def drain(self):
        # The fluid occupies the tail of the particle array. The next emission reinitialises each slot.
        self.release()
        w = self.world
        w.n = self.first
        w.n_particles[None] = self.first
        w._emit_acc[0] = 0.0
        self.can.latched = False
        self.can.angle = yard.READY_TILT
        self.can.a = self.can.b = self.can.nozzle()
        self.refresh()

    def unpin(self, all_pins):
        order = [1, 0, 3, 2]
        ids = [i for i in order if self.corner[i]]
        if ids:
            ids = ids if all_pins else ids[:1]
            self.world.release_pins(0, ids)
            self.corner[ids] = False

    def nearest(self, ray, start, end, radius):
        # CPU picking uses the same copy of positions as the displayed mesh.
        o, d = ray
        rel = self.x[start:end] - o.astype("f4")
        t = rel @ d.astype("f4")
        dist = rel - t[:, None] * d.astype("f4")
        t[(np.einsum("ij,ij->i", dist, dist) > radius**2) | (t < 0)] = np.inf
        j = int(np.argmin(t))
        return (start + j, float(t[j])) if np.isfinite(t[j]) else (None, np.inf)

    def cut(self, ray):
        j, _ = self.nearest(ray, 0, self.ncloth, 0.019)
        if j is None:
            return False
        x = self.x[j]
        if self.cut_at is not None and np.linalg.norm(self.cut_at - x) < 0.025:
            return False
        self.cut_at = x.copy()
        self.world.cloth.puncture(x, 0.057)
        self.mesh_faces = self.faces[self.world.cloth.alive_triangles()]
        return True

    def pick(self, ray):
        o, d = ray
        # Several local-space spheres cover the body, handle and nozzle, including the handle opening.
        m = self.can.matrix()
        points = np.array(
            [
                [0, 0.055, 0.08],
                [0, 0.05, 0.16],
                [0, 0.13, 0.12],
                [0, -0.09, 0.08],
                [0, -0.16, 0.115],
                [0, -0.22, 0.155],
                yard.ROSE_FACE,
            ]
        )
        centres = points @ m[:3, :3].T + m[:3, 3]
        along = (centres - o) @ d
        dist = np.linalg.norm(centres - o - along[:, None] * d, axis=1)
        radii = np.array([0.148, 0.116, 0.089, 0.06, 0.05, 0.054, 0.066])
        if np.any((dist < radii) & (along > 0)):
            return "can", None
        j, t = self.nearest(ray, 0, len(self.x), self.world.radius * 2.6)
        # Pick a duck through a thin layer of water, but never through foreground cloth.
        if j is None or j >= self.first:
            k, near = self.nearest(ray, self.ncloth, self.first, self.world.radius * 3.0)
            if k is not None and near <= t + 0.085:
                j = k
        if j is None:
            return "", None
        if j < self.ncloth:
            return "cloth", j
        if j < self.first:
            return "duck", next(k for k, ids in enumerate(self.ducks) if ids[0] <= j <= ids[-1])
        return "water", j

    def grab(self, ray, normal):
        self.release()
        kind, j = self.pick(ray)
        if not kind:
            return ""
        w = self.world
        shelf = kind == "duck" and bool(self.parked[j])
        if kind == "can":
            point = self.can.grip.copy()
            normal = np.array([0.0, 0.0, 1.0])
            ids = []
        elif kind == "duck":
            point = self.centres[j].astype(float)
            ids = self.ducks[j]
            if self.parked[j]:
                w.release_body(j)
                self.parked[j] = False
        elif kind == "cloth":
            point = self.x[j].astype(float)
            ids = np.flatnonzero(np.linalg.norm(self.x[: self.ncloth] - point, axis=1) < 0.033)
            ids = np.setdiff1d(ids, self.pins[self.corner])
        else:
            point = self.x[j].astype(float)
            ids = self.first + np.flatnonzero(np.linalg.norm(self.x[self.first :] - point, axis=1) < 0.062)
        hit = on_plane(ray, point, normal)
        if hit is None:
            return ""
        self.drag = {
            "kind": kind,
            "index": j,
            "shelf": shelf,
            "point": point,
            "target": point.copy(),
            "origin": point.copy(),
            "normal": normal,
            "shift": point - hit,
            "ids": ids,
            "offsets": self.x[ids] - point,
            "velocity": np.zeros(3),
        }
        return kind

    def move(self, ray):
        if not self.drag:
            return
        g = self.drag
        p = on_plane(ray, g["origin"], g["normal"])
        if p is None:
            return
        p += g["shift"]
        if g["kind"] == "can":
            self.can.target[:2] = p[:2]
        else:
            if g["shelf"]:
                # Lift new ducks over the lip. The cursor picks a landing spot on the pool.
                aim = on_plane(ray, np.array([0.0, 0.0, 0.42]), np.array([0.0, 0.0, 1.0]))
                if aim is not None and np.linalg.norm(p - g["origin"]) > 0.015:
                    p = np.array([*np.clip(aim[:2], -1.3, 1.3), 1.02])
                    if g["point"][2] < 0.94:
                        p[:2] = g["origin"][:2]
            g["target"] = np.clip(p, (-1.5, -1.2, 0.055), (1.5, 1.2, 1.6))

    def release(self):
        if self.drag:
            self.world.detach()
            if self.drag["kind"] == "duck":
                i = self.drag["index"]
                self.world.throw_body(i, self.centres[i], self.drag["velocity"])
        self.drag = None
