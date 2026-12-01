"""Position Based Fluids (Macklin & Müller 2013) with two-way solid coupling.

Density constraint of fluid particle i (number-density form, unit mass):

    rho_i = sum_fluid W(x_i - x_j) + sum_solid psi_s W(x_i - x_s)
    C_i   = rho_i / rho0 - 1

psi_s = rho0 / sum_{solid k} W(x_s - x_k) is the boundary-particle weight of Akinci et al. 2012:
a thin sheet of cloth particles then "looks like" a full wall to the fluid.

Projection (XPBD with zero compliance, CFM epsilon):

    lambda_i = -C_i / (sum_k w_k |grad_k C_i|^2 + eps)
    dx_i     = 1/rho0 * [ sum_fluid (lc_i + lc_j + s_corr) gradW_ij + sum_solid psi_s la_i gradW_is ]
    dx_s     = w_s psi_s / rho0 * sum_fluid la_i gradW(x_s - x_i)      <- reaction on solids

w are inverse masses relative to a fluid particle, so a heavy solid barely moves while a light
one is pushed around: buoyancy and splashing come out of the same constraint (two-way coupling).

Compression (C > 0) is always resolved in full: lc = la = lambda. Tension (C < 0, a particle with
too few neighbours) is only kept in part:
    lc = fluid_cohesion * lambda   between water particles: acts like surface tension, so jets stay
                                   connected and pools settle into smooth surfaces
    la = fluid_adhesion * lambda   between water and solid particles: how much water clings to a body
With fluid_cohesion_fade = (lo, hi), lc is further scaled by smoothstep((rho_i / rho0 - lo) / (hi - lo)):
a one-particle filament (rho / rho0 ~ 0.2) then has no cohesion and breaks up, as a real one pinches
into droplets within milliseconds; the surface of bulk water (~0.5-0.7) keeps most of it.
Both partners of a pair read the same stored value, so every pair term is equal and opposite and
momentum is conserved. After the position solve, vorticity confinement and XSPH viscosity modify
the velocities.

Walls (fluid_wall_density, off by default). The analytic colliders have no particles, so water
next to the deck or a tub wall counts as under-dense, and cohesion pulls it off the wall. A
collider can therefore add what is missing behind it: the layers of a rest lattice at the distances
z_k = s + (2k+1) r from a particle at signed distance s (the fluid's first layer rests at s = r),
each spread over its plane (areal density 1/d^2), which is exact for laterally averaged positions:

    density   rho_wall = 1/d^2 sum_k pi poly6 / 4 (h^2 - z_k^2)^4        (poly6 over a plane)
    gradient  1/d^2 sum_k dD/dz(z_k) n,   D(z) = 30/h^6 (h (h-z)^4 / 4 - (h-z)^5 / 5)   (spiky)

The wall is immovable (no reaction); compression pushes water off it, tension follows the adhesion
rule (la), so with fluid_adhesion = 0 a wall never pulls water. (A continuum half-space instead
overestimates the missing density at s = r by 14 % of itself: the first layer then starts with
2.6 % compression, a shock.) Measured at r = 3 mm, it did not calm the start of still water in the
tub (that noise floor, ~3 cm/s, is the PBF solve's own). Alone it does not keep a film on the deck
from tearing into a lace of rivulets either; with adhesion (the wall pulls the water) and more wall
friction it does: the water wets the deck and a spill stays one puddle (scenes/backyard.py).
"""

import math

import numpy as np
import taichi as ti

from ..scene import FLUID, RIGID


def lattice_constants(spacing: float, h: float):
    """Rest number density rho0 and rest-state gradient norm S0 of a cubic lattice."""
    poly6 = 315.0 / (64.0 * math.pi * h ** 9)
    spiky = -45.0 / (math.pi * h ** 6)
    n = int(math.ceil(h / spacing)) + 1
    g = np.arange(-n, n + 1)
    pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) * spacing
    r2 = (pts ** 2).sum(1)
    inside = r2 < h * h
    rho0 = float((poly6 * (h * h - r2[inside]) ** 3).sum())
    r = np.sqrt(r2[inside & (r2 > 0)])
    grad = np.abs(spiky) * (h - r) ** 2
    s0 = float((grad ** 2).sum()) / rho0 ** 2
    return rho0, s0, int(inside.sum())


@ti.data_oriented
class FluidSolver:
    def __init__(self, world):
        self.world = world
        prm = world.params
        r = world.radius
        self.h = 4.0 * r
        self.h2 = self.h * self.h
        self.poly6 = 315.0 / (64.0 * math.pi * self.h ** 9)
        self.spiky = -45.0 / (math.pi * self.h ** 6)
        self.rho0, self.s0, self.n_rest = lattice_constants(2.0 * r, self.h)
        self.eps = prm.fluid_relaxation * self.s0
        dq = prm.scorr_dq * self.h
        self.w_dq = self.poly6 * (self.h2 - dq * dq) ** 3
        self.k_corr = prm.scorr_k / self.s0
        self.n_corr = int(prm.scorr_n)
        self.vort = prm.vorticity * self.h
        self.xsph_rate = prm.xsph
        self.cohesion = float(prm.fluid_cohesion)
        self.adhesion = self.cohesion if prm.fluid_adhesion is None else float(prm.fluid_adhesion)
        self.fading = bool(prm.fluid_cohesion_fade)
        self.fade = tuple(float(v) for v in prm.fluid_cohesion_fade) if self.fading else (0.0, 1.0)
        self.walls = world.collider_shapes
        self.n_walls = self.walls.count if prm.fluid_wall_density else 0
        d = 2.0 * r
        self.wall_rho = math.pi * self.poly6 / (4.0 * d * d * self.rho0)  # layer density / rho0
        self.wall_grad = 30.0 / (self.h ** 6 * d * d * self.rho0)          # layer gradient / rho0
        self.wall_layers = int(math.ceil(2.0 * self.h / d)) + 1           # layers within h of a particle

        cap = world.capacity
        self.lam_s = ti.field(float, shape=cap)    # lc: lambda as seen by water neighbours
        self.lam_a_s = ti.field(float, shape=cap)  # la: lambda as seen by solid neighbours
        self.psi_s = ti.field(float, shape=cap)
        self.omega_s = ti.Vector.field(3, float, shape=cap)
        self.wall_g_s = ti.Vector.field(3, float, shape=cap)  # walls' part of grad C_i

    # ------------------------------------------------------------------ SPH kernels
    @ti.func
    def W(self, r2):
        res = 0.0
        if r2 < self.h2:
            x = self.h2 - r2
            res = self.poly6 * x * x * x
        return res

    @ti.func
    def grad_w(self, r):
        res = ti.Vector([0.0, 0.0, 0.0])
        rl = r.norm()
        if 1e-9 < rl < self.h:
            x = self.h - rl
            res = (self.spiky * x * x / rl) * r
        return res

    @ti.func
    def wall_terms(self, s):
        """Density (relative to rho0) and gradient factor (along the wall normal, divided by rho0) of
        the lattice layers missing behind a wall at signed distance s (see the module docstring)."""
        rho = 0.0
        slope = 0.0
        r = 0.25 * self.h
        for k in ti.static(range(self.wall_layers)):
            z = s + (2 * k + 1) * r
            az = ti.abs(z)
            if az < self.h:
                q = self.h2 - z * z
                rho += q * q * q * q
                t = self.h - az
                slope -= z * t * t * t
        return self.wall_rho * rho, self.wall_grad * slope

    # ------------------------------------------------------------------ host API
    def post_velocity(self, dt: float):
        self._post_velocity(dt, min(self.xsph_rate * dt, 1.0))  # XSPH per substep: independent of dt

    # ------------------------------------------------------------------ kernels (ordered top-level loops)
    @ti.kernel
    def solve_density(self, tension: float):
        """One PBF iteration: gather predicted positions, lambda, position correction, apply.
        `tension` scales cohesion and adhesion (World ramps them in while a scene settles)."""
        w = self.world
        for k in range(w.n_particles[None]):
            w.ps[k] = w.p[w.grid.sorted_id[k]]
        for k in range(w.n_particles[None]):
            self._lambda(k, tension)
        for k in range(w.n_particles[None]):
            self._delta(k)
        for i in range(w.n_particles[None]):
            if w.w[i] > 0.0:
                w.p[i] += w.dp[i]

    @ti.kernel
    def _post_velocity(self, dt: float, xsph: float):
        """Vorticity confinement and XSPH viscosity on the velocities of this substep."""
        w = self.world
        for k in range(w.n_particles[None]):
            i = w.grid.sorted_id[k]
            w.ps[k] = w.p[i]
            w.vs[k] = w.v[i]
        for k in range(w.n_particles[None]):
            self._vorticity(k)
        for k in range(w.n_particles[None]):
            self._vorticity_xsph(k, dt, xsph)

    @ti.kernel
    def compute_psi(self):
        """Boundary weights psi_s of rigid particles (Akinci et al. 2012); fluid keeps psi = 1."""
        w = self.world
        g = w.grid
        for k in range(w.n_particles[None]):
            psi = 0.0  # cloth is not a density boundary: its triangles are handled by ShellContact
            if w.phase_s[k] == FLUID:
                psi = 1.0
            elif w.phase_s[k] == RIGID:
                xi = w.ps[k]
                delta = 0.0
                c = g.cell_coord(xi)
                for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                    bk = g.bucket(c + off)
                    for kk in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                        if w.phase_s[kk] == RIGID:
                            delta += self.W((xi - w.ps[kk]).norm_sqr())
                psi = self.rho0 / ti.max(delta, 1e-6 * self.rho0)
            self.psi_s[k] = psi

    @ti.func
    def _lambda(self, k, tension):
        w = self.world
        g = w.grid
        lam_c = 0.0
        lam_a = 0.0
        wall_g = ti.Vector([0.0, 0.0, 0.0])
        if w.phase_s[k] == FLUID:
            xi = w.ps[k]
            rho = 0.0
            grad_i = ti.Vector([0.0, 0.0, 0.0])
            sum_g2 = 0.0
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for kk in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    r = xi - w.ps[kk]
                    r2 = r.dot(r)
                    if r2 < self.h2:
                        if w.phase_s[kk] == FLUID:
                            rho += self.W(r2)
                            if kk != k:
                                gr = self.grad_w(r) / self.rho0
                                grad_i += gr
                                sum_g2 += gr.dot(gr)
                        else:
                            psi = self.psi_s[kk]
                            rho += psi * self.W(r2)
                            gr = psi * self.grad_w(r) / self.rho0
                            grad_i += gr
                            sum_g2 += w.w_s[kk] * gr.dot(gr)
            if ti.static(self.n_walls > 0):
                for wc in range(self.n_walls):
                    dist, nrm = self.walls.sdf(wc, xi)
                    if dist < self.h:
                        rho_w, slope = self.wall_terms(dist)
                        rho += self.rho0 * rho_w
                        wall_g += slope * nrm
                grad_i += wall_g
            C = rho / self.rho0 - 1.0
            den = sum_g2 + grad_i.dot(grad_i) + self.eps
            lam_c = -C / den
            lam_a = lam_c
            if C < 0.0:  # under-dense (free surface / spray): weak cohesion and adhesion only
                share = 1.0
                if ti.static(self.fading):
                    t = ti.min(ti.max((rho / self.rho0 - self.fade[0]) / (self.fade[1] - self.fade[0]), 0.0), 1.0)
                    share = t * t * (3.0 - 2.0 * t)
                lam_c = -(C * (self.cohesion * tension * share)) / den
                lam_a = -(C * (self.adhesion * tension)) / den
        self.lam_s[k] = lam_c
        self.lam_a_s[k] = lam_a
        if ti.static(self.n_walls > 0):
            self.wall_g_s[k] = wall_g

    @ti.func
    def _delta(self, k):
        w = self.world
        g = w.grid
        i = g.sorted_id[k]
        acc = ti.Vector([0.0, 0.0, 0.0])
        ph = w.phase_s[k]
        if ph == FLUID or w.w_s[k] > 0.0:
            xi = w.ps[k]
            lam_i = self.lam_s[k]
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for kk in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    if kk != k:
                        r = xi - w.ps[kk]
                        r2 = r.dot(r)
                        if r2 < self.h2:
                            if ph == FLUID:
                                if w.phase_s[kk] == FLUID:
                                    s_corr = 0.0
                                    if ti.static(self.k_corr > 0.0):
                                        s_corr = -self.k_corr * ti.pow(self.W(r2) / self.w_dq, self.n_corr)
                                    acc += (lam_i + self.lam_s[kk] + s_corr) * self.grad_w(r)
                                else:
                                    acc += self.psi_s[kk] * self.lam_a_s[k] * self.grad_w(r)
                            elif w.phase_s[kk] == FLUID:
                                acc += self.lam_a_s[kk] * self.grad_w(r)
            if ph == FLUID:
                if ti.static(self.n_walls > 0):
                    acc += self.lam_a_s[k] * self.rho0 * self.wall_g_s[k]  # walls: no reaction
                acc /= self.rho0
            else:
                acc *= w.w_s[k] * self.psi_s[k] / self.rho0
        w.dp[i] = acc

    @ti.func
    def _vorticity(self, k):
        w = self.world
        g = w.grid
        om = ti.Vector([0.0, 0.0, 0.0])
        if w.phase_s[k] == FLUID:
            xi = w.ps[k]
            vi = w.vs[k]
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for kk in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    if kk != k and w.phase_s[kk] == FLUID:
                        om += (w.vs[kk] - vi).cross(self.grad_w(xi - w.ps[kk]))
            om /= self.rho0
        self.omega_s[k] = om

    @ti.func
    def _vorticity_xsph(self, k, dt, xsph):
        w = self.world
        g = w.grid
        if w.phase_s[k] == FLUID:
            xi = w.ps[k]
            vi = w.vs[k]
            eta = ti.Vector([0.0, 0.0, 0.0])
            visc = ti.Vector([0.0, 0.0, 0.0])
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for kk in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    if kk != k and w.phase_s[kk] == FLUID:
                        r = xi - w.ps[kk]
                        r2 = r.dot(r)
                        if r2 < self.h2:
                            eta += self.omega_s[kk].norm() * self.grad_w(r)
                            visc += (w.vs[kk] - vi) * self.W(r2)
            force = ti.Vector([0.0, 0.0, 0.0])
            if eta.norm() > 1e-9:
                force = self.vort * eta.normalized().cross(self.omega_s[k])
            w.v[g.sorted_id[k]] = vi + dt * force + (xsph / self.rho0) * visc
