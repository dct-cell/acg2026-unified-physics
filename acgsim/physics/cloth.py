"""XPBD cloth: stretch + bending distance constraints, long-range attachments and tearing.

Constraints (Macklin, Müller & Chentanez 2016, XPBD):

    C = |x_a - x_b| - L0,      alpha~ = alpha / dt^2
    dlambda = (-C - alpha~ lambda) / (w_a + w_b + alpha~)
    x_a += w_a dlambda n,  x_b -= w_b dlambda n,  lambda += dlambda

Stretch constraints live on mesh edges. Bending uses a distance constraint between the two
vertices opposite a shared edge (soft, large compliance). Compliances are given in SI units (m/N)
and converted to the solver's mass unit (one fluid particle) by multiplying with m_fluid.

Parallel Gauss-Seidel: constraints are greedily graph-coloured on the host so that no two
constraints of one colour share a vertex. Each colour is one kernel launch whose threads never
write the same particle, which converges much faster than Jacobi averaging.

Long-range attachments (Kim et al. 2012) keep every vertex within its rest distance of each pinned
vertex, preventing the "rubber" overstretch of heavily loaded cloth. Tearing removes a stretch
constraint (and the bending constraints across it) once its strain exceeds a threshold.
"""

import numpy as np
import taichi as ti

STRETCH, BEND = 0, 1


def mesh_edges(triangles: np.ndarray):
    """Unique edges, and for every triangle the ids of its edges (01, 12, 20)."""
    t = np.asarray(triangles, np.int64)
    all_e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    all_e.sort(axis=1)
    edges, inverse = np.unique(all_e, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    tri_edges = np.stack([inverse[: len(t)], inverse[len(t): 2 * len(t)], inverse[2 * len(t):]], 1)
    return edges, tri_edges


def bending_pairs(triangles: np.ndarray, tri_edges: np.ndarray, n_edges: int):
    """For each interior edge: the two opposite vertices and the edge id."""
    t = np.asarray(triangles, np.int64)
    owners = [[] for _ in range(n_edges)]
    for ti_, es in enumerate(tri_edges):
        for e in es:
            owners[e].append(ti_)
    pairs, refs = [], []
    for e, tris in enumerate(owners):
        if len(tris) != 2:
            continue
        t0, t1 = t[tris[0]], t[tris[1]]
        shared = set(t0) & set(t1)
        c = [v for v in t0 if v not in shared]
        d = [v for v in t1 if v not in shared]
        if len(c) == 1 and len(d) == 1:
            pairs.append((c[0], d[0]))
            refs.append(e)
    return np.asarray(pairs, np.int64).reshape(-1, 2), np.asarray(refs, np.int64)


def greedy_coloring(ij: np.ndarray, n_vertices: int) -> np.ndarray:
    """Colour constraints so that constraints sharing a vertex get different colours."""
    used = np.zeros(n_vertices, dtype=np.uint64)
    colors = np.empty(len(ij), dtype=np.int64)
    for c, (a, b) in enumerate(ij):
        mask = int(used[a] | used[b])
        col = 0
        while mask & (1 << col):
            col += 1
        if col >= 64:
            raise RuntimeError("more than 64 colours needed")
        colors[c] = col
        bit = np.uint64(1 << col)
        used[a] |= bit
        used[b] |= bit
    return colors


@ti.data_oriented
class ClothSolver:
    def __init__(self, world, cloths, offsets):
        self.world = world
        ij, rest, comp, ctype, ref = [], [], [], [], []
        tris, tri_edge_global = [], []
        lra_by_anchor = []
        self.tear_strain = 0.0
        self.cloth_ranges = []  # (vertex offset, n_vertices, triangle offset, n_triangles)
        n_constraints = 0
        n_tris = 0
        for cloth, off in zip(cloths, offsets):
            X = np.asarray(cloth.vertices, np.float64)
            T = np.asarray(cloth.triangles, np.int64)
            edges, tri_edges = mesh_edges(T)
            L = np.linalg.norm(X[edges[:, 0]] - X[edges[:, 1]], axis=1) * cloth.pre_tension
            stretch_base = n_constraints
            ij.append(edges + off)
            rest.append(L)
            comp.append(np.full(len(edges), cloth.stretch_compliance * world.m_fluid))
            ctype.append(np.full(len(edges), STRETCH))
            ref.append(np.arange(len(edges)) + stretch_base)
            n_constraints += len(edges)

            pairs, prefs = bending_pairs(T, tri_edges, len(edges))
            if len(pairs) and cloth.bend_compliance >= 0:
                Lb = np.linalg.norm(X[pairs[:, 0]] - X[pairs[:, 1]], axis=1)
                ij.append(pairs + off)
                rest.append(Lb)
                comp.append(np.full(len(pairs), cloth.bend_compliance * world.m_fluid))
                ctype.append(np.full(len(pairs), BEND))
                ref.append(prefs + stretch_base)
                n_constraints += len(pairs)

            tris.append(T + off)
            tri_edge_global.append(tri_edges + stretch_base)
            self.cloth_ranges.append((off, len(X), n_tris, len(T)))
            n_tris += len(T)

            if cloth.long_range and len(cloth.pinned):
                free = np.setdiff1d(np.arange(len(X)), cloth.pinned)
                for q in cloth.pinned:
                    d0 = np.linalg.norm(X[free] - X[q], axis=1) * (1.0 + cloth.long_range_slack)
                    lra_by_anchor.append((free + off, int(q + off), d0))
            self.tear_strain = max(self.tear_strain, cloth.tear_strain)

        ij = np.concatenate(ij)
        rest = np.concatenate(rest)
        comp = np.concatenate(comp)
        ctype = np.concatenate(ctype)
        ref = np.concatenate(ref)
        colors = greedy_coloring(ij, world.capacity)
        order = np.argsort(colors, kind="stable")
        new_pos = np.empty_like(order)
        new_pos[order] = np.arange(len(order))
        ij, rest, comp, ctype = ij[order], rest[order], comp[order], ctype[order]
        ref = new_pos[ref[order]]
        tri_edges_all = new_pos[np.concatenate(tri_edge_global)]
        counts = np.bincount(colors, minlength=colors.max() + 1)
        self.color_ranges = []
        start = 0
        for cnt in counts:
            self.color_ranges.append((start, start + int(cnt)))
            start += int(cnt)

        self.n_constraints = len(ij)
        self.n_colors = len(self.color_ranges)
        self.c_ij = ti.Vector.field(2, ti.i32, shape=self.n_constraints)
        self.c_rest = ti.field(ti.f32, shape=self.n_constraints)
        self.c_comp = ti.field(ti.f32, shape=self.n_constraints)
        self.c_type = ti.field(ti.i32, shape=self.n_constraints)
        self.c_ref = ti.field(ti.i32, shape=self.n_constraints)
        self.c_alive = ti.field(ti.i32, shape=self.n_constraints)
        self.c_lambda = ti.field(ti.f32, shape=self.n_constraints)
        self.c_ij.from_numpy(ij.astype(np.int32))
        self.c_rest.from_numpy(rest.astype(np.float32))
        self.c_comp.from_numpy(comp.astype(np.float32))
        self.c_type.from_numpy(ctype.astype(np.int32))
        self.c_ref.from_numpy(ref.astype(np.int32))
        self.c_alive.fill(1)

        self.triangles = np.concatenate(tris).astype(np.int32)
        self.tri_edges = tri_edges_all.astype(np.int64)

        self.lra = []
        for verts, anchor, d0 in lra_by_anchor:
            fv = ti.field(ti.i32, shape=len(verts))
            fd = ti.field(ti.f32, shape=len(verts))
            fv.from_numpy(verts.astype(np.int32))
            fd.from_numpy(d0.astype(np.float32))
            self.lra.append((fv, anchor, fd, len(verts)))

    # ------------------------------------------------------------------ host API
    def begin_substep(self):
        self.c_lambda.fill(0.0)

    def solve(self, dt: float):
        inv_dt2 = 1.0 / (dt * dt)
        for begin, end in self.color_ranges:
            self._solve_range(begin, end, inv_dt2)
        for fv, anchor, fd, n in self.lra:
            self._long_range(fv, anchor, fd, n)

    def tear(self):
        if self.tear_strain > 0.0:
            self._tear(self.tear_strain)

    def puncture(self, center, radius: float):
        self._puncture(ti.math.vec3(*center), float(radius))

    def alive_triangles(self) -> np.ndarray:
        alive = self.c_alive.to_numpy()
        return alive[self.tri_edges].min(axis=1).astype(bool)

    # ------------------------------------------------------------------ kernels
    @ti.kernel
    def _solve_range(self, begin: ti.i32, end: ti.i32, inv_dt2: ti.f32):
        w = self.world
        for c in range(begin, end):
            if self.c_alive[c] == 1 and self.c_alive[self.c_ref[c]] == 1:
                a = self.c_ij[c][0]
                b = self.c_ij[c][1]
                wa = w.w[a]
                wb = w.w[b]
                if wa + wb > 0.0:
                    d = w.p[a] - w.p[b]
                    L = d.norm()
                    if L > 1e-9:
                        n = d / L
                        C = L - self.c_rest[c]
                        alpha = self.c_comp[c] * inv_dt2
                        dl = (-C - alpha * self.c_lambda[c]) / (wa + wb + alpha)
                        self.c_lambda[c] += dl
                        w.p[a] += wa * dl * n
                        w.p[b] -= wb * dl * n

    @ti.kernel
    def _long_range(self, verts: ti.template(), anchor: ti.i32, d0: ti.template(), n: ti.i32):
        w = self.world
        for k in range(n):  # outermost loop must stay at kernel top level to be parallel
            v = verts[k]
            if w.w[anchor] == 0.0 and w.w[v] > 0.0:
                d = w.p[v] - w.p[anchor]
                L = d.norm()
                if L > d0[k]:
                    w.p[v] -= (L - d0[k]) * d / L

    @ti.kernel
    def _tear(self, max_strain: ti.f32):
        w = self.world
        for c in range(self.n_constraints):
            if self.c_type[c] == STRETCH and self.c_alive[c] == 1:
                a = self.c_ij[c][0]
                b = self.c_ij[c][1]
                strain = (w.p[a] - w.p[b]).norm() / self.c_rest[c] - 1.0
                if strain > max_strain:
                    self.c_alive[c] = 0

    @ti.kernel
    def _puncture(self, center: ti.math.vec3, radius: ti.f32):
        w = self.world
        for c in range(self.n_constraints):
            if self.c_type[c] == STRETCH:
                a = self.c_ij[c][0]
                b = self.c_ij[c][1]
                mid = 0.5 * (w.p[a] + w.p[b])
                if (mid - center).norm() < radius:
                    self.c_alive[c] = 0
