"""Analytic signed-distance colliders: an infinite plane and an open-top box (tank).

Each particle closer than its radius r to a collider surface is projected out along the SDF
normal, then Coulomb friction removes (part of) its tangential displacement in this substep.
"""

import taichi as ti

from ..scene import FLUID, PLANE, TANK


@ti.data_oriented
class Colliders:
    def __init__(self, world, colliders):
        self.world = world
        self.count = len(colliders)
        n = max(1, self.count)
        self.kind = ti.field(ti.i32, shape=n)
        self.a = ti.Vector.field(3, ti.f32, shape=n)
        self.b = ti.Vector.field(3, ti.f32, shape=n)
        self.fric = ti.field(ti.f32, shape=n)
        self.fluid_friction = world.params.fluid_wall_friction
        for idx, c in enumerate(colliders):
            self.kind[idx] = c.kind
            self.a[idx] = c.a
            self.b[idx] = c.b
            self.fric[idx] = c.friction

    def solve(self) -> None:
        if self.count:
            self._solve()

    @ti.func
    def sdf(self, c, x):
        """Signed distance (positive in free space) and outward normal of collider c at x."""
        a = self.a[c]
        b = self.b[c]
        dist = 1e9
        n = ti.Vector([0.0, 0.0, 1.0])
        if self.kind[c] == PLANE:  # a: point on the plane, b: normal
            n = b.normalized()
            dist = (x - a).dot(n)
        elif self.kind[c] == TANK:  # a: centre, b: half extents; walls and floor, no lid
            q = x - a
            room = b - ti.abs(q)
            dist = room[0]
            n = ti.Vector([-1.0 if q[0] > 0 else 1.0, 0.0, 0.0])
            if room[1] < dist:
                dist = room[1]
                n = ti.Vector([0.0, -1.0 if q[1] > 0 else 1.0, 0.0])
            if room[2] < dist and q[2] < 0:
                dist = room[2]
                n = ti.Vector([0.0, 0.0, 1.0])
        return dist, n

    @ti.kernel
    def _solve(self):
        w = self.world
        r = w.radius
        for i in range(w.n_particles[None]):
            if w.w[i] > 0.0:
                x = w.p[i]
                mu = self.fluid_friction
                for c in range(self.count):
                    dist, nrm = self.sdf(c, x)
                    pen = r - dist
                    if pen > 0.0:
                        x += pen * nrm
                        if w.phase[i] != FLUID:
                            mu = self.fric[c]
                        disp = x - w.x[i]
                        tang = disp - disp.dot(nrm) * nrm
                        lt = tang.norm()
                        if lt > 1e-12:
                            if lt < mu * pen:
                                x -= tang
                            else:
                                x -= tang * ti.min(mu * pen / lt, 1.0)
                w.p[i] = x
