"""Rigid bodies as particle clusters projected by shape matching (Müller et al. 2005).

Each body stores the rest offsets q_i of its particles in the body frame. After the other
constraints have moved the particles, the best rigid transform is found in the least-squares
sense (Procrustes problem):

    c = sum m_i x_i / M,     A = sum m_i (x_i - c) q_i^T,     A = U S V^T,   R = U V^T

and every particle is snapped to its goal x_i = c + R q_i. Translation preserves linear momentum
exactly; the inertia tensor is represented implicitly by the particle mass distribution.
"""

import numpy as np
import taichi as ti

from ..scene import RIGID


@ti.data_oriented
class RigidSolver:
    def __init__(self, world, bodies, offsets, inv_masses):
        self.world = world
        self.n_bodies = len(bodies)
        nb = self.n_bodies
        self.ranges = [(int(off), len(b.local_points)) for b, off in zip(bodies, offsets)]
        self.mass = ti.field(ti.f32, shape=nb)
        self.active_mass = ti.field(ti.f32, shape=nb)  # mass of the particles that are not held
        self.com = ti.Vector.field(3, ti.f32, shape=nb)
        self.com_acc = ti.Vector.field(3, ti.f32, shape=nb)
        self.A = ti.Matrix.field(3, 3, ti.f32, shape=nb)
        self.R = ti.Matrix.field(3, 3, ti.f32, shape=nb)
        self.rq = ti.Vector.field(3, ti.f32, shape=world.capacity)

        rq = np.zeros((world.capacity, 3), np.float32)
        masses = np.zeros(nb, np.float32)
        for b, (body, (off, n)) in enumerate(zip(bodies, self.ranges)):
            q = np.asarray(body.local_points, np.float64)
            q = q - q.mean(axis=0)
            rq[off:off + n] = q
            w = inv_masses[off:off + n]
            masses[b] = float(np.sum(1.0 / w)) if np.all(w > 0) else 0.0
            self.R[b] = np.asarray(body.rotation, np.float32).tolist()
            self.com[b] = list(body.position)
        self.rq.from_numpy(rq)
        self.mass.from_numpy(masses)

    def project(self):
        self._accumulate()
        self._match()

    def transforms(self):
        return self.com.to_numpy(), self.R.to_numpy()

    @ti.kernel
    def _accumulate(self):
        w = self.world
        for b in range(self.n_bodies):
            self.com_acc[b] = ti.Vector([0.0, 0.0, 0.0])
            self.active_mass[b] = 0.0
            self.A[b] = ti.Matrix.zero(ti.f32, 3, 3)
        for i in range(w.n_particles[None]):
            if w.phase[i] == RIGID and w.w[i] > 0.0:
                b = w.group[i]
                self.com_acc[b] += w.p[i] / w.w[i]
                self.active_mass[b] += 1.0 / w.w[i]

    @ti.kernel
    def _match(self):
        w = self.world
        for b in range(self.n_bodies):
            if self.active_mass[b] > 0.0:  # held bodies keep their last pose
                self.com[b] = self.com_acc[b] / self.active_mass[b]
        for i in range(w.n_particles[None]):
            if w.phase[i] == RIGID and w.w[i] > 0.0:
                b = w.group[i]
                self.A[b] += ((w.p[i] - self.com[b]) / w.w[i]).outer_product(self.rq[i])
        for b in range(self.n_bodies):
            if self.active_mass[b] > 0.0:
                U, S, V = ti.svd(self.A[b])
                self.R[b] = U @ V.transpose()
        for i in range(w.n_particles[None]):
            if w.phase[i] == RIGID and w.w[i] > 0.0:
                b = w.group[i]
                w.p[i] = self.com[b] + self.R[b] @ self.rq[i]
