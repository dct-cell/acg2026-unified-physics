"""XPBD cloth: stretch + bending distance constraints, long-range attachments and tearing.

Constraints (Macklin, Müller & Chentanez 2016, XPBD):

    C = |x_a - x_b| - L0,      alpha~ = alpha / dt^2
    dlambda = (-C - alpha~ lambda) / (w_a + w_b + alpha~)
    x_a += w_a dlambda n,  x_b -= w_b dlambda n,  lambda += dlambda

Stretch constraints live on mesh edges. Bending uses a distance constraint between the two
vertices opposite a shared edge (soft, large compliance). Compliances are given in SI units (m/N)
and converted to the solver's mass unit (one fluid particle) by multiplying with m_fluid.

Parallel Gauss-Seidel: constraints are greedily graph-coloured on the host so that no two
constraints of one colour share a vertex. Each colour is one parallel loop whose threads never
write the same particle, which converges much faster than Jacobi averaging. The colour loops are
unrolled (ti.static) into a single kernel: top-level loops of a kernel run one after another, so
the colours stay ordered without one kernel launch per colour.

Long-range attachments (Kim et al. 2012) keep every vertex within its rest distance of each pinned
vertex, preventing the "rubber" overstretch of heavily loaded cloth.

Tearing removes a stretch constraint (and the bending constraints across it) once its strain
exceeds a threshold. Intact material breaks at tear_strain; an edge of a triangle that is already
torn breaks at the lower crack_strain. This stands in for the stress concentration at a crack tip,
which a mesh with one edge per particle spacing cannot resolve, and lets a puncture run as a crack.
Breaks are decided for all edges first and applied afterwards, so a crack advances at most one
edge per substep, independent of thread order.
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


def edge_triangles(tri_edges: np.ndarray, n_edges: int) -> np.ndarray:
    """The (up to two) triangles adjacent to every edge; -1 where missing (boundary edges)."""
    et = np.full((n_edges, 2), -1, np.int64)
    for t, es in enumerate(tri_edges):
        for e in es:
            et[e, 0 if et[e, 0] < 0 else 1] = t
    return et


def bending_pairs(triangles: np.ndarray, edge_tris: np.ndarray):
    """For each interior edge: the two opposite vertices and the edge id."""
    t = np.asarray(triangles, np.int64)
    pairs, refs = [], []
    for e, (ta, tb) in enumerate(edge_tris):
        if tb < 0:
            continue
        t0, t1 = t[ta], t[tb]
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
        ij, rest, comp, ctype, ref, tear, crack, adj = [], [], [], [], [], [], [], []
        tris, tri_edge_global = [], []
        lra_by_anchor = []
        self.cloth_ranges = []  # (vertex offset, n_vertices, triangle offset, n_triangles)
        n_constraints = 0
        n_tris = 0
        for cloth, off in zip(cloths, offsets):
            X = np.asarray(cloth.vertices, np.float64)
            T = np.asarray(cloth.triangles, np.int64)
            edges, tri_edges = mesh_edges(T)
            edge_tris = edge_triangles(tri_edges, len(edges))
            L = np.linalg.norm(X[edges[:, 0]] - X[edges[:, 1]], axis=1) * cloth.pre_tension
            stretch_base = n_constraints
            ij.append(edges + off)
            rest.append(L)
            comp.append(np.full(len(edges), cloth.stretch_compliance * world.m_fluid))
            ctype.append(np.full(len(edges), STRETCH))
            ref.append(np.arange(len(edges)) + stretch_base)
            tear.append(np.full(len(edges), cloth.tear_strain))
            crack.append(np.full(len(edges), cloth.crack_strain or cloth.tear_strain))
            adj.append(np.where(edge_tris >= 0, edge_tris + n_tris, -1))
            n_constraints += len(edges)

            pairs, prefs = bending_pairs(T, edge_tris)
            if len(pairs) and cloth.bend_compliance >= 0:
                Lb = np.linalg.norm(X[pairs[:, 0]] - X[pairs[:, 1]], axis=1) * cloth.pre_tension
                ij.append(pairs + off)
                rest.append(Lb)
                comp.append(np.full(len(pairs), cloth.bend_compliance * world.m_fluid))
                ctype.append(np.full(len(pairs), BEND))
                ref.append(prefs + stretch_base)
                tear.append(np.zeros(len(pairs)))  # a bending constraint dies with its edge (c_ref)
                crack.append(np.zeros(len(pairs)))
                adj.append(np.full((len(pairs), 2), -1))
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

        ij, rest, comp, ctype, ref = (np.concatenate(a) for a in (ij, rest, comp, ctype, ref))
        tear, crack, adj = (np.concatenate(a) for a in (tear, crack, adj))
        colors = greedy_coloring(ij, world.capacity)
        order = np.argsort(colors, kind="stable")
        new_pos = np.empty_like(order)
        new_pos[order] = np.arange(len(order))
        ij, rest, comp, ctype, tear, crack, adj = (a[order] for a in (ij, rest, comp, ctype, tear, crack, adj))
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
        self.c_tear = ti.field(ti.f32, shape=self.n_constraints)       # 0 = unbreakable
        self.c_crack = ti.field(ti.f32, shape=self.n_constraints)
        self.c_tris = ti.Vector.field(2, ti.i32, shape=self.n_constraints)  # adjacent triangles of an edge
        self.c_break = ti.field(ti.i32, shape=self.n_constraints)
        self.c_ij.from_numpy(ij.astype(np.int32))
        self.c_rest.from_numpy(rest.astype(np.float32))
        self.c_comp.from_numpy(comp.astype(np.float32))
        self.c_type.from_numpy(ctype.astype(np.int32))
        self.c_ref.from_numpy(ref.astype(np.int32))
        self.c_tear.from_numpy(tear.astype(np.float32))
        self.c_crack.from_numpy(crack.astype(np.float32))
        self.c_tris.from_numpy(adj.astype(np.int32))
        self.c_alive.fill(1)
        self.breakable = bool((tear > 0).any())

        self.triangles = np.concatenate(tris).astype(np.int32)
        self.tri_edges = tri_edges_all.astype(np.int64)
        self.tri_edge = ti.Vector.field(3, ti.i32, shape=len(self.triangles))
        self.tri_edge.from_numpy(self.tri_edges.astype(np.int32))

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
        for _ in range(self.world.params.cloth_iterations):
            self._solve_colors(inv_dt2)
        if self.lra:
            self._long_range()

    def tear(self):
        if self.breakable:
            self._find_breaks()
            self._apply_breaks()

    def puncture(self, center, radius: float):
        self._puncture(ti.math.vec3(*center), float(radius))

    def alive_triangles(self) -> np.ndarray:
        alive = self.c_alive.to_numpy()
        return alive[self.tri_edges].min(axis=1).astype(bool)

    # ------------------------------------------------------------------ kernels
    @ti.func
    def tri_alive(self, t):
        e = self.tri_edge[t]
        return self.c_alive[e[0]] * self.c_alive[e[1]] * self.c_alive[e[2]]

    @ti.kernel
    def _solve_colors(self, inv_dt2: ti.f32):
        for k in ti.static(range(self.n_colors)):
            for c in range(self.color_ranges[k][0], self.color_ranges[k][1]):
                self._project(c, inv_dt2)

    @ti.func
    def _project(self, c, inv_dt2):
        w = self.world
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
    def _long_range(self):
        w = self.world
        for a in ti.static(range(len(self.lra))):  # one loop per anchor: a vertex is written once per loop
            verts, anchor, d0, n = ti.static(self.lra[a])
            for k in range(n):
                v = verts[k]
                if w.w[anchor] == 0.0 and w.w[v] > 0.0:
                    d = w.p[v] - w.p[anchor]
                    L = d.norm()
                    if L > d0[k]:
                        w.p[v] -= (L - d0[k]) * d / L

    @ti.kernel
    def _find_breaks(self):
        w = self.world
        for c in range(self.n_constraints):
            self.c_break[c] = 0
            if self.c_alive[c] == 1 and self.c_tear[c] > 0.0:
                limit = self.c_tear[c]
                for s in ti.static(range(2)):  # at the tip of a crack
                    t = self.c_tris[c][s]
                    if t >= 0 and self.tri_alive(t) == 0:
                        limit = self.c_crack[c]
                a = self.c_ij[c][0]
                b = self.c_ij[c][1]
                if (w.p[a] - w.p[b]).norm() > (1.0 + limit) * self.c_rest[c]:
                    self.c_break[c] = 1

    @ti.kernel
    def _apply_breaks(self):
        for c in range(self.n_constraints):
            if self.c_break[c] == 1:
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
