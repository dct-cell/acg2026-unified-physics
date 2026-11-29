"""Leak-proof contact between cloth *triangles* and fluid / rigid particles (two-way, with friction).

A one-particle-thick sheet has holes between its vertices, and both the fluid pressure solve and
fast rigid bodies push particles through them. We therefore treat the cloth as a continuous
surface:

  1. for a particle i, find the nearest cloth vertex (grid query) and test the triangles of its
     one-ring; keep the closest point q = b0 x_a + b1 x_b + b2 x_c and the triangle normal n;
  2. the side of the sheet the particle belongs to is decided at the *start* of the substep
     (sign of (x_i - x_a) . n0), so a particle that crossed the sheet is pulled back, not pushed through;
  3. constraint  C = side (p_i - q) . n - tau >= 0, solved as a 4-body XPBD contact:

        dlambda = -C / (w_i + sum_k b_k^2 w_k)
        p_i += w_i dlambda m,    p_k -= w_k b_k dlambda m      (m = side n, k = a, b, c)

     followed by Coulomb friction on the relative tangential displacement of i and q.

The reaction on the three vertices lets water load, stretch and sag the cloth (two-way coupling).
Torn triangles (any edge broken) are ignored so water escapes through tears. A particle of a
*sharp* rigid body (a dart) does not bounce off: the triangle it penetrates is cut, and the cloth's
tearing model takes it from there. Every fluid contact also marks the triangle's vertices as wet;
wetness decays slowly and is exported for rendering.
"""

import math

import numpy as np
import taichi as ti

from ..geometry.query import barycentric, closest_point_triangle
from ..scene import CLOTH, FLUID, RIGID


@ti.data_oriented
class ShellContact:
    def __init__(self, world, cloth_solver):
        prm = world.params
        self.world = world
        self.cloth = cloth_solver
        self.tau = prm.shell_thickness * world.radius
        self.mu_fluid = prm.fluid_wall_friction
        self.mu_s = prm.friction_static
        self.mu_k = prm.friction_dynamic
        self.dry_rate = 1.0 / prm.cloth_dry_time
        self.has_sharp = world.rigid is not None and any(b.sharp for b in world.scene.rigids)

        ranges = cloth_solver.cloth_ranges
        self.first = ranges[0][0]
        self.n_verts = sum(nv for _, nv, _, _ in ranges)
        tris = cloth_solver.triangles.astype(np.int64)
        self.n_tris = len(tris)
        local = (tris - self.first).reshape(-1)
        counts = np.bincount(local, minlength=self.n_verts)
        start = np.concatenate([[0], np.cumsum(counts)])
        order = np.argsort(local, kind="stable") // 3  # triangle ids grouped by vertex (one-rings)

        self.tri = ti.Vector.field(3, ti.i32, shape=self.n_tris)
        self.ring_start = ti.field(ti.i32, shape=self.n_verts + 1)
        self.ring = ti.field(ti.i32, shape=len(order))
        self.tri.from_numpy(tris.astype(np.int32))
        self.ring_start.from_numpy(start.astype(np.int32))
        self.ring.from_numpy(order.astype(np.int32))
        self.cdp = ti.Vector.field(3, ti.f32, shape=self.n_verts)
        self.ccnt = ti.field(ti.i32, shape=self.n_verts)
        self.wet = ti.field(ti.f32, shape=self.n_verts)

    def solve(self):
        self._collide()
        self._apply()

    def dry(self, dt: float):
        self._dry(math.exp(-self.dry_rate * dt))

    def wetness(self) -> np.ndarray:
        return self.wet.to_numpy()

    @ti.kernel
    def _collide(self):
        w = self.world
        g = w.grid
        for v in range(self.n_verts):
            self.cdp[v] = ti.Vector([0.0, 0.0, 0.0])
            self.ccnt[v] = 0
        for k in range(w.n_particles[None]):
            i = g.sorted_id[k]
            w.dp[i] = ti.Vector([0.0, 0.0, 0.0])
            ph = w.phase_s[k]
            if (ph == FLUID or ph == RIGID) and w.w[i] > 0.0:
                pi = w.p[i]
                best_d2 = 4.0 * self.tau * self.tau
                best_v = -1
                c = g.cell_coord(w.ps[k])
                for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                    cc = c + off
                    if g.valid(cc):
                        cid = g.cell_index(cc)
                        for kk in range(g.cell_start[cid], g.cell_start[cid + 1]):
                            if w.phase_s[kk] == CLOTH:
                                j = g.sorted_id[kk]
                                d2 = (pi - w.p[j]).norm_sqr()
                                if d2 < best_d2:
                                    best_d2 = d2
                                    best_v = j
                if best_v >= 0:
                    lv = best_v - self.first
                    best_dist = 1e9
                    best_t = -1
                    best_q = pi
                    for r in range(self.ring_start[lv], self.ring_start[lv + 1]):
                        t = self.ring[r]
                        if self.cloth.tri_alive(t) == 1:
                            a, b, cc_ = self.tri[t][0], self.tri[t][1], self.tri[t][2]
                            q = closest_point_triangle(pi, w.p[a], w.p[b], w.p[cc_])
                            dist = (pi - q).norm()
                            if dist < best_dist:
                                best_dist = dist
                                best_t = t
                                best_q = q
                    if best_t >= 0 and best_dist < 2.0 * self.tau:
                        self._resolve(i, best_t, best_q, ph == FLUID)

    @ti.func
    def _resolve(self, i, t, q, is_fluid):
        w = self.world
        a, b, c = self.tri[t][0], self.tri[t][1], self.tri[t][2]
        pa, pb, pc = w.p[a], w.p[b], w.p[c]
        pi = w.p[i]
        n = (pb - pa).cross(pc - pa).normalized(1e-20)
        n0 = (w.x[b] - w.x[a]).cross(w.x[c] - w.x[a])
        side = 1.0
        if (w.x[i] - w.x[a]).dot(n0) < 0.0:
            side = -1.0
        m = side * n
        C = (pi - q).dot(m) - self.tau
        la, lb, lc = a - self.first, b - self.first, c - self.first
        if is_fluid:
            self.wet[la] = 1.0
            self.wet[lb] = 1.0
            self.wet[lc] = 1.0
        if C < 0.0 and self._pierces(i):
            for k in ti.static(range(3)):
                self.cloth.c_alive[self.cloth.tri_edge[t][k]] = 0
        elif C < 0.0:
            bc = ti.max(barycentric(q, pa, pb, pc), 0.0)
            bc /= ti.max(bc.sum(), 1e-12)
            wi = w.w[i]
            wsum = wi + w.w[a] * bc[0] ** 2 + w.w[b] * bc[1] ** 2 + w.w[c] * bc[2] ** 2
            dl = -C / wsum
            corr = dl * m
            # Coulomb friction on the relative tangential motion of the particle and the contact point
            rel = (pi - w.x[i]) - (bc[0] * (pa - w.x[a]) + bc[1] * (pb - w.x[b]) + bc[2] * (pc - w.x[c]))
            rel_t = rel - rel.dot(m) * m
            lt = rel_t.norm()
            mu_s = self.mu_s
            mu_k = self.mu_k
            if is_fluid:
                mu_s = self.mu_fluid
                mu_k = self.mu_fluid
            if lt > 1e-12:
                pen = -C
                if lt < mu_s * pen:
                    corr -= rel_t / wsum
                else:
                    corr -= rel_t * ti.min(mu_k * pen / lt, 1.0) / wsum
            w.dp[i] = wi * corr
            self.cdp[la] -= w.w[a] * bc[0] * corr
            self.cdp[lb] -= w.w[b] * bc[1] * corr
            self.cdp[lc] -= w.w[c] * bc[2] * corr
            self.ccnt[la] += 1
            self.ccnt[lb] += 1
            self.ccnt[lc] += 1

    @ti.func
    def _pierces(self, i):
        res = False
        if ti.static(self.has_sharp):
            w = self.world
            res = w.phase[i] == RIGID and w.rigid.sharp[w.group[i]] == 1
        return res

    @ti.kernel
    def _apply(self):
        w = self.world
        for i in range(w.n_particles[None]):
            if w.phase[i] == FLUID or w.phase[i] == RIGID:
                w.p[i] += w.dp[i]
        for v in range(self.n_verts):
            if self.ccnt[v] > 0:
                w.p[self.first + v] += self.cdp[v] / ti.cast(self.ccnt[v], ti.f32)

    @ti.kernel
    def _dry(self, factor: ti.f32):
        for v in range(self.n_verts):
            self.wet[v] *= factor
