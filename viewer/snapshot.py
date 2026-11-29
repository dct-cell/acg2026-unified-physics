"""Off-screen GGUI snapshots for quick visual checks (no window needed)."""

import numpy as np
import taichi as ti

from acgsim.scene import CLOTH, RIGID


@ti.data_oriented
class Snapshotter:
    def __init__(self, world, camera=None, res=(1280, 720), show_window=False):
        self.world = world
        self.window = ti.ui.Window("acgsim", res, show_window=show_window, vsync=show_window)
        self.canvas = self.window.get_canvas()
        self.canvas.set_background_color((0.08, 0.08, 0.1))
        self.scene = self.window.get_scene()
        self.camera = ti.ui.Camera()
        cam = camera or {"pos": (1.4, -1.6, 1.0), "look": (0.0, 0.0, 0.25)}
        self.camera.position(*cam["pos"])
        self.camera.lookat(*cam["look"])
        self.camera.up(0.0, 0.0, 1.0)
        self.camera.fov(40)
        self.colors = ti.Vector.field(3, ti.f32, shape=world.capacity)
        self.mesh = None
        if world.cloth is not None:
            ranges = world.cloth.cloth_ranges
            n_verts = sum(nv for _, nv, _, _ in ranges)
            first = ranges[0][0]
            tris = world.cloth.triangles - first  # cloth vertices are contiguous from the first offset
            self.cloth_first = first
            self.n_cloth_verts = n_verts
            self.n_cloth_tris = len(tris)
            self.cv = ti.Vector.field(3, ti.f32, shape=n_verts)
            self.cn = ti.Vector.field(3, ti.f32, shape=n_verts)
            self.ct = ti.Vector.field(3, ti.i32, shape=len(tris))
            self.ci = ti.field(ti.i32, shape=3 * len(tris))
            self.ct.from_numpy(tris.astype(np.int32))
            self.ci.from_numpy(tris.reshape(-1).astype(np.int32))
            self.mesh = True

    @ti.kernel
    def _color(self):
        w = self.world
        for i in range(w.n_particles[None]):
            ph = w.phase[i]
            c = ti.Vector([0.1, 0.35, 0.9]) + ti.min(w.v[i].norm() / 3.0, 1.0) * ti.Vector([0.7, 0.6, 0.1])
            if ph == CLOTH:
                c = ti.Vector([0.95, 0.35, 0.25])
            elif ph == RIGID:
                c = ti.Vector([0.95, 0.8, 0.2])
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
        for v in range(self.n_cloth_verts):
            self.cn[v] = self.cn[v].normalized(1e-12)

    def render(self):
        w = self.world
        self._color()
        self.scene.set_camera(self.camera)
        self.scene.ambient_light((0.35, 0.35, 0.35))
        self.scene.point_light(pos=(2.0, -2.0, 3.0), color=(1.0, 1.0, 1.0))
        self.scene.point_light(pos=(-2.0, 1.0, 2.0), color=(0.4, 0.4, 0.5))
        start = self.cloth_first + self.n_cloth_verts if self.mesh else 0
        if w.n > start:
            self.scene.particles(w.x, radius=w.radius, per_vertex_color=self.colors,
                                 index_offset=start, index_count=w.n - start)
        if self.mesh:
            self._cloth_geometry()
            self.scene.mesh(self.cv, indices=self.ci, normals=self.cn, color=(0.9, 0.3, 0.25), two_sided=True)
        self.canvas.scene(self.scene)

    def save(self, path):
        self.render()
        self.window.save_image(str(path))
