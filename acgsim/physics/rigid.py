"""Rigid bodies as particle clusters projected by shape matching (Müller et al. 2005).

Each body stores the rest offsets q_i of its particles in the body frame. After the other
constraints have moved the particles, the best rigid transform is found in the least-squares
sense (Procrustes problem):

    c = sum m_i x_i / M,     A = sum m_i (x_i - c) q_i^T,     A = U S V^T,   R = U V^T

and every particle is snapped to its goal x_i = c + R q_i. Translation preserves linear momentum
exactly; the inertia tensor is represented implicitly by the particle mass distribution.

The two sums are reductions over each body's particles. Rigid particles are contiguous in the
particle arrays, so they are cut into chunks that never straddle two bodies: one thread sums a
chunk serially and adds it to its body with a single atomic (instead of one atomic per particle
on the same few addresses, which serialises on the GPU).

Positions are summed relative to the previous centre of mass, c = c_prev + sum m_i (x_i - c_prev) / M:
float32 sums of absolute positions (metres) lose about 1e-6 m per projection, and the position-based
velocity update v = (x - x_prev) / dt turns every such error into a lasting velocity error of
1e-6 m / dt; at thousands of substeps per second a body then drifted by about 1 m/s per second.
"""

import numpy as np
import taichi as ti

CHUNK = 64


@ti.data_oriented
class RigidSolver:
    def __init__(self, world, bodies, offsets):
        self.world = world
        self.n_bodies = len(bodies)
        nb = self.n_bodies
        self.ranges = [(int(off), len(b.local_points)) for b, off in zip(bodies, offsets)]
        self.first = self.ranges[0][0]
        self.count = sum(n for _, n in self.ranges)
        chunks = [(s, min(s + CHUNK, off + n), b) for b, (off, n) in enumerate(self.ranges)
                  for s in range(off, off + n, CHUNK)]
        self.n_chunks = len(chunks)
        self.chunk = ti.Vector.field(3, ti.i32, shape=self.n_chunks)  # start, end, body
        self.chunk.from_numpy(np.asarray(chunks, np.int32))
        self.active_mass = ti.field(ti.f32, shape=nb)  # mass of the particles that are not held
        self.com = ti.Vector.field(3, ti.f32, shape=nb)
        self.com_acc = ti.Vector.field(3, ti.f32, shape=nb)
        self.A = ti.Matrix.field(3, 3, ti.f32, shape=nb)
        self.R = ti.Matrix.field(3, 3, ti.f32, shape=nb)
        self.rq = ti.Vector.field(3, ti.f32, shape=world.capacity)
        self.sharp = ti.field(ti.i32, shape=nb)
        self.sharp.from_numpy(np.array([b.sharp for b in bodies], np.int32))

        rq = np.zeros((world.capacity, 3), np.float32)
        for b, (body, (off, n)) in enumerate(zip(bodies, self.ranges)):
            rq[off:off + n] = body.local_points  # rest offsets from the centre of mass (geometry.shapes._rigid)
            self.R[b] = np.asarray(body.rotation, np.float32).tolist()
            self.com[b] = list(body.position)
        self.rq.from_numpy(rq)

    def project(self):
        self._project()

    def transforms(self):
        return self.com.to_numpy(), self.R.to_numpy()

    @ti.kernel
    def _project(self):
        w = self.world
        # (top-level loops run one after another)
        for b in range(self.n_bodies):
            self.com_acc[b] = ti.Vector([0.0, 0.0, 0.0])
            self.active_mass[b] = 0.0
            self.A[b] = ti.Matrix.zero(ti.f32, 3, 3)
        for c in range(self.n_chunks):
            b = self.chunk[c][2]
            acc = ti.Vector([0.0, 0.0, 0.0])
            m = 0.0
            for i in range(self.chunk[c][0], self.chunk[c][1]):
                if w.w[i] > 0.0:
                    acc += (w.p[i] - self.com[b]) / w.w[i]  # relative to the last centre: small numbers
                    m += 1.0 / w.w[i]
            self.com_acc[b] += acc
            self.active_mass[b] += m
        for b in range(self.n_bodies):
            if self.active_mass[b] > 0.0:  # held bodies keep their last pose
                self.com[b] += self.com_acc[b] / self.active_mass[b]
        for c in range(self.n_chunks):
            b = self.chunk[c][2]
            A = ti.Matrix.zero(ti.f32, 3, 3)
            for i in range(self.chunk[c][0], self.chunk[c][1]):
                if w.w[i] > 0.0:
                    A += ((w.p[i] - self.com[b]) / w.w[i]).outer_product(self.rq[i])
            self.A[b] += A
        for b in range(self.n_bodies):
            if self.active_mass[b] > 0.0:
                U, S, V = ti.svd(self.A[b])
                self.R[b] = U @ V.transpose()
        for i in range(self.first, self.first + self.count):
            if w.w[i] > 0.0:
                b = w.group[i]
                w.p[i] = self.com[b] + self.R[b] @ self.rq[i]
