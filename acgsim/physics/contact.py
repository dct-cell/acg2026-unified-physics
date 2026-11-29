"""Particle-particle contacts between different objects, with position-based Coulomb friction.

Every non-fluid pair closer than the contact distance d0 gets the unilateral constraint

    C(x_i, x_j) = (x_i - x_j) . n - d0 >= 0,

projected with inverse-mass weights (Newton's third law -> two-way coupling). Contacts are solved
Jacobi-style: each particle gathers the corrections of all its contacts and applies the average.
Friction (Macklin et al. 2014, Sec. 6.1) removes the relative tangential displacement accumulated
in this substep, fully (static) or limited by mu_k * penetration (kinetic).

Anti-tunnelling: for pairs involving cloth (a one-particle-thick sheet), n is taken from the
positions at the *start* of the substep, so a particle that crossed the sheet during prediction is
pushed back to the side it came from instead of through the sheet.

Pairs that are skipped: fluid-fluid (handled by the density constraint), particles of the same
rigid body, cloth particles that are already close in the rest configuration (mesh neighbours, so
only genuine self-collisions remain), and - when a scene has ShellContact - every cloth/non-cloth
pair, which is then resolved against the cloth triangles instead.
"""

import taichi as ti

from ..scene import CLOTH, FLUID, RIGID


@ti.data_oriented
class ContactSolver:
    def __init__(self, world):
        self.world = world
        prm = world.params
        r = world.radius
        self.d_solid = 2.0 * r
        self.d_fluid = prm.fluid_solid_gap * r
        self.self_filter2 = (prm.cloth_self_filter * 2.0 * r) ** 2
        self.mu_s = prm.friction_static
        self.mu_k = prm.friction_dynamic
        self.sor = prm.sor
        self.skip_shell_pairs = False  # True when ShellContact handles cloth-fluid and cloth-rigid pairs

    def solve(self):
        self._contacts(self.skip_shell_pairs)
        self.world.apply_dp_averaged(self.sor)

    @ti.kernel
    def _contacts(self, skip_shell_pairs: ti.template()):
        w = self.world
        g = w.grid
        for k in range(w.n_particles[None]):
            i = g.sorted_id[k]
            acc = ti.Vector([0.0, 0.0, 0.0])
            cnt = 0
            wi = w.w_s[k]
            if wi > 0.0:
                phi = w.phase_s[k]
                xi = w.ps[k]
                c = g.cell_coord(xi)
                for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                    cc = c + off
                    if g.valid(cc):
                        cid = g.cell_index(cc)
                        for kk in range(g.cell_start[cid], g.cell_start[cid + 1]):
                            phj = w.phase_s[kk]
                            skip = kk == k or (phi == FLUID and phj == FLUID)
                            if ti.static(skip_shell_pairs):
                                if (phi == CLOTH) != (phj == CLOTH):
                                    skip = True
                            if phi == RIGID and phj == RIGID and w.group_s[k] == w.group_s[kk]:
                                skip = True
                            if phi == CLOTH and phj == CLOTH and w.group_s[k] == w.group_s[kk]:
                                if (w.rest_s[k] - w.rest_s[kk]).norm_sqr() < self.self_filter2:
                                    skip = True
                            if not skip:
                                d0 = self.d_solid
                                if phi == FLUID or phj == FLUID:
                                    d0 = self.d_fluid
                                r = xi - w.ps[kk]
                                r2 = r.dot(r)
                                if 1e-14 < r2 < 4.0 * d0 * d0:
                                    n = r / ti.sqrt(r2)
                                    if phi == CLOTH or phj == CLOTH:
                                        r0 = w.xs[k] - w.xs[kk]
                                        l0 = r0.norm()
                                        if l0 > 1e-9:
                                            n = r0 / l0
                                    s = r.dot(n)
                                    lateral2 = r2 - s * s
                                    if s < d0 and lateral2 < d0 * d0:
                                        wsum = wi + w.w_s[kk]
                                        pen = d0 - s
                                        corr = (pen * wi / wsum) * n
                                        if phi != FLUID and phj != FLUID:
                                            rel = (xi - w.xs[k]) - (w.ps[kk] - w.xs[kk])
                                            rel_t = rel - rel.dot(n) * n
                                            lt = rel_t.norm()
                                            if lt > 1e-12:
                                                if lt < self.mu_s * pen:
                                                    corr -= (wi / wsum) * rel_t
                                                else:
                                                    corr -= (wi / wsum) * rel_t * ti.min(self.mu_k * pen / lt, 1.0)
                                        acc += corr
                                        cnt += 1
            w.dp[i] = acc
            w.dcount[i] = cnt
