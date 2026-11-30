"""Analytic signed-distance colliders: an infinite plane, an open-top box (tank) and a tub.

Each particle closer than its radius r to a collider surface is projected out along the SDF
normal, then Coulomb friction removes (part of) its tangential displacement in this substep.

The tub is a solid of revolution standing on the ground: in the half-plane (rho, z) its cross-section
is a sloped wall on a floor, both reaching down into the ground, so nothing can slip underneath it.
Each piece's signed distance is the largest distance to its edge lines (exact on the faces, slightly
conservative at corners), the union takes the smaller of the two, and the 2-D normal is turned back
into 3-D along the radial direction. So water inside the tub, water over the rim and water (or a dart)
outside it all see the right surface.
"""

import taichi as ti

from ..scene import FLUID, PLANE, TANK, TUB, Collider


@ti.data_oriented
class ColliderShapes:
    """Geometry of the analytic colliders: signed distance and outward normal, usable without a World
    (the solver below, and post-processing tools that read the colliders from scene.json)."""

    def __init__(self, colliders):
        self.count = len(colliders)
        n = max(1, self.count)
        self.kind = ti.field(ti.i32, shape=n)
        self.a = ti.Vector.field(3, ti.f32, shape=n)
        self.b = ti.Vector.field(3, ti.f32, shape=n)
        self.fric = ti.field(ti.f32, shape=n)
        self.thick = ti.field(ti.f32, shape=n)
        for idx, c in enumerate(colliders):
            self.kind[idx] = c.kind
            self.a[idx] = c.a
            self.b[idx] = c.b
            self.fric[idx] = c.friction
            self.thick[idx] = c.thickness

    @classmethod
    def from_metadata(cls, entries):
        """Colliders listed in scene.json (World.static_metadata)."""
        keys = ("kind", "a", "b", "friction", "thickness", "name")
        return cls([Collider(**{k: tuple(e[k]) if k in ("a", "b") else e[k] for k in keys if k in e})
                    for e in entries])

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
        elif self.kind[c] == TUB:  # a: floor centre, b: (inner radius at floor, at rim, rim height above it)
            q = x - a
            rho = ti.sqrt(q[0] * q[0] + q[1] * q[1])
            t = self.thick[c]
            slope = (b[1] - b[0]) / b[2]
            cs = 1.0 / ti.sqrt(1.0 + slope * slope)
            r_in = b[0] + slope * q[2]
            # wall: inner face (facing the axis), outer face, rim top
            dist = (r_in - rho) * cs
            n2 = ti.Vector([-cs, slope * cs])
            if (rho - r_in - t) * cs > dist:
                dist = (rho - r_in - t) * cs
                n2 = ti.Vector([cs, -slope * cs])
            if q[2] - b[2] > dist:
                dist = q[2] - b[2]
                n2 = ti.Vector([0.0, 1.0])
            # floor: top face and its outer edge, which continues down into the ground
            df = q[2]
            nf = ti.Vector([0.0, 1.0])
            if rho - b[0] - t > df:
                df = rho - b[0] - t
                nf = ti.Vector([1.0, 0.0])
            if df < dist:
                dist = df
                n2 = nf
            radial = ti.Vector([q[0], q[1], 0.0]) / ti.max(rho, 1e-9)
            n = n2[0] * radial + ti.Vector([0.0, 0.0, n2[1]])
        return dist, n



@ti.data_oriented
class Colliders:
    """Projects particles out of the colliders, then Coulomb friction (fluid uses fluid_wall_friction)."""

    def __init__(self, world, shapes: ColliderShapes):
        self.world = world
        self.shapes = shapes
        self.fluid_friction = world.params.fluid_wall_friction

    def solve(self) -> None:
        if self.shapes.count:
            self._solve()

    @ti.kernel
    def _solve(self):
        w = self.world
        cs = self.shapes
        r = w.radius
        for i in range(w.n_particles[None]):
            if w.w[i] > 0.0:
                x = w.p[i]
                mu = self.fluid_friction
                for c in range(cs.count):
                    dist, nrm = cs.sdf(c, x)
                    pen = r - dist
                    if pen > 0.0:
                        x += pen * nrm
                        if w.phase[i] != FLUID:
                            mu = cs.fric[c]
                        disp = x - w.x[i]
                        tang = disp - disp.dot(nrm) * nrm
                        lt = tang.norm()
                        if lt > 1e-12:
                            if lt < mu * pen:
                                x -= tang
                            else:
                                x -= tang * ti.min(mu * pen / lt, 1.0)
                w.p[i] = x
