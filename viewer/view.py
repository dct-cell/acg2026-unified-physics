"""Draw a World with GGUI: water as particles, cloth as a mesh (torn triangles hidden), rigid bodies
as their meshes moved by the shape-matching transforms. Shared by the off-screen snapshots and the
interactive viewer."""

import numpy as np
import taichi as ti

from acgsim.scene import FLUID

BODY_COLORS = [(0.95, 0.78, 0.2), (0.85, 0.35, 0.2), (0.3, 0.7, 0.4), (0.6, 0.6, 0.65), (0.75, 0.45, 0.8)]


@ti.data_oriented
class WorldView:
    def __init__(self, world):
        self.world = world
        self.colors = ti.Vector.field(3, ti.f32, shape=world.capacity)
        self.fluid_start = sum(len(c.vertices) for c in world.scene.cloths) + \
            sum(len(b.local_points) for b in world.scene.rigids)

        self.cloth = world.cloth is not None
        if self.cloth:
            ranges = world.cloth.cloth_ranges
            self.cloth_first = ranges[0][0]  # cloth vertices are contiguous
            self.n_cloth_verts = sum(nv for _, nv, _, _ in ranges)
            tris = world.cloth.triangles - self.cloth_first
            self.n_cloth_tris = len(tris)
            self.cv = ti.Vector.field(3, ti.f32, shape=self.n_cloth_verts)
            self.cn = ti.Vector.field(3, ti.f32, shape=self.n_cloth_verts)
            self.ct = ti.Vector.field(3, ti.i32, shape=len(tris))
            self.ci = ti.field(ti.i32, shape=3 * len(tris))
            self.ct.from_numpy(tris.astype(np.int32))

        self.rigid = world.rigid is not None
        if self.rigid:
            bodies = world.scene.rigids
            verts = np.concatenate([b.mesh_vertices for b in bodies]).astype(np.float32)
            starts = np.cumsum([0] + [len(b.mesh_vertices) for b in bodies])
            tris = np.concatenate([b.mesh_triangles + s for b, s in zip(bodies, starts)]).astype(np.int32)
            owner = np.concatenate([np.full(len(b.mesh_vertices), k) for k, b in enumerate(bodies)]).astype(np.int32)
            colors = np.asarray([BODY_COLORS[k % len(BODY_COLORS)] for k in owner], np.float32)
            self.n_body_verts = len(verts)
            self.bq = ti.Vector.field(3, ti.f32, shape=len(verts))     # body-frame vertices
            self.bv = ti.Vector.field(3, ti.f32, shape=len(verts))     # world-space vertices
            self.bowner = ti.field(ti.i32, shape=len(verts))
            self.bcolor = ti.Vector.field(3, ti.f32, shape=len(verts))
            self.bi = ti.field(ti.i32, shape=tris.size)
            self.bq.from_numpy(verts)
            self.bowner.from_numpy(owner)
            self.bcolor.from_numpy(colors)
            self.bi.from_numpy(tris.reshape(-1))

    def draw(self, scene):
        w = self.world
        scene.ambient_light((0.35, 0.35, 0.35))
        scene.point_light(pos=(2.0, -2.0, 3.0), color=(1.0, 1.0, 1.0))
        scene.point_light(pos=(-2.0, 1.0, 2.0), color=(0.4, 0.4, 0.5))
        if w.n > self.fluid_start:
            self._fluid_colors()
            scene.particles(w.x, radius=w.radius, per_vertex_color=self.colors,
                            index_offset=self.fluid_start, index_count=w.n - self.fluid_start)
        if self.cloth:
            self._cloth_geometry()
            scene.mesh(self.cv, indices=self.ci, normals=self.cn, color=(0.9, 0.3, 0.25), two_sided=True)
        if self.rigid:
            self._body_geometry()
            scene.mesh(self.bv, indices=self.bi, per_vertex_color=self.bcolor, two_sided=True)

    @ti.kernel
    def _fluid_colors(self):
        w = self.world
        for i in range(self.fluid_start, w.n_particles[None]):
            c = ti.Vector([0.1, 0.35, 0.9]) + ti.min(w.v[i].norm() / 3.0, 1.0) * ti.Vector([0.7, 0.6, 0.1])
            if w.phase[i] != FLUID:  # left the domain
                c = ti.Vector([0.3, 0.3, 0.3])
            self.colors[i] = c

    @ti.kernel
    def _cloth_geometry(self):
        for v in range(self.n_cloth_verts):
            self.cv[v] = self.world.x[self.cloth_first + v]
            self.cn[v] = ti.Vector([0.0, 0.0, 0.0])
        for t in range(self.n_cloth_tris):
            a, b, c = self.ct[t][0], self.ct[t][1], self.ct[t][2]
            n = (self.cv[b] - self.cv[a]).cross(self.cv[c] - self.cv[a])
            self.cn[a] += n
            self.cn[b] += n
            self.cn[c] += n
            cut = self.world.cloth.tri_alive(t) == 0
            self.ci[3 * t] = a  # torn triangles are drawn degenerate
            self.ci[3 * t + 1] = ti.select(cut, a, b)
            self.ci[3 * t + 2] = ti.select(cut, a, c)
        for v in range(self.n_cloth_verts):
            self.cn[v] = self.cn[v].normalized(1e-12)

    @ti.kernel
    def _body_geometry(self):
        r = self.world.rigid
        for k in range(self.n_body_verts):
            b = self.bowner[k]
            self.bv[k] = r.com[b] + r.R[b] @ self.bq[k]
