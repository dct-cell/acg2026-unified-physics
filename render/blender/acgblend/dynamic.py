"""Objects that change every frame: the water surface, cloth sheets and rigid bodies."""

import bpy
import numpy as np
from mathutils import Matrix, Vector

from acgsim.export import read_ply

from .common import link, set_geometry
from .materials import cloth_material, principled, water_material
from .set_dressing import import_model


class WaterView:
    """The reconstructed water surface of the current frame (render/reconstruct.py)."""

    def __init__(self, cfg, mesh_dir):
        self.mesh_dir = mesh_dir
        self.obj = link(bpy.data.objects.new("Water", bpy.data.meshes.new("Water")))
        self.obj.data.materials.append(water_material(cfg["water"]))

    def update(self, frame):
        ply = self.mesh_dir / f"fluid_{frame:05d}.ply"
        if ply.exists():
            m = read_ply(ply)
            set_geometry(self.obj.data, m["vertices"], m["faces"], m.get("normals"))


class ClothView:
    def __init__(self, ci, tris, x0, c):
        self.ci = ci
        self.tris = tris
        self.n_alive = len(tris)
        self.mesh = bpy.data.meshes.new(f"Cloth{ci}")
        set_geometry(self.mesh, x0, tris)
        self._planar_uv(x0, tris)
        self.mesh.attributes.new("wet", "FLOAT", "POINT")
        obj = link(bpy.data.objects.new(f"Cloth{ci}", self.mesh))
        self.mesh.materials.append(cloth_material(c))
        sol = obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = c["thickness"]
        sol.offset = 0.0
        sub = obj.modifiers.new("Subdivision", "SUBSURF")
        sub.levels = sub.render_levels = 1

    def _planar_uv(self, x0, tris):
        uv = self.mesh.uv_layers.new(name="UV")
        lo, hi = x0.min(0), x0.max(0)
        span = np.maximum(hi - lo, 1e-6)
        uvs = (x0[tris.reshape(-1)][:, :2] - lo[:2]) / span[:2]
        uv.data.foreach_set("uv", np.ascontiguousarray(uvs, np.float32).ravel())

    def update(self, fr):
        x = fr[f"cloth{self.ci}_x"]
        alive = fr[f"cloth{self.ci}_alive"]
        if alive.sum() != self.n_alive:  # torn: rebuild the faces (UVs and attributes with them)
            self.n_alive = int(alive.sum())
            set_geometry(self.mesh, x, self.tris[alive])
            self._planar_uv(x, self.tris[alive])
            self.mesh.attributes.new("wet", "FLOAT", "POINT")
        else:
            self.mesh.vertices.foreach_set("co", np.ascontiguousarray(x, np.float32).ravel())
        if f"cloth{self.ci}_wet" in fr:
            self.mesh.attributes["wet"].data.foreach_set("value", np.ascontiguousarray(fr[f"cloth{self.ci}_wet"]))
        self.mesh.update()


class RigidViews:
    """One empty per body (moved by the shape-matching transform) carrying its glTF model or mesh."""

    def __init__(self, meta):
        self.bodies = []
        for bi, rm in enumerate(meta["rigids"]):
            body = link(bpy.data.objects.new(f"Body{bi}", None))
            if rm.get("model"):
                holder = import_model(rm["model"]["path"], f"Body{bi}_model")
                holder.parent = body
                holder.matrix_basis = Matrix(rm["model"]["matrix"])
            else:
                mesh = bpy.data.meshes.new(rm["name"])
                set_geometry(mesh, np.asarray(rm["vertices"]), np.asarray(rm["triangles"]))
                obj = link(bpy.data.objects.new(rm["name"], mesh))
                light = rm.get("density", 500) < 1000
                obj.data.materials.append(principled(rm["name"], color=(0.55, 0.36, 0.18) if light else (0.6, 0.6, 0.62),
                                                     roughness=0.35 if light else 0.25, metallic=0.0 if light else 1.0))
                obj.parent = body
            self.bodies.append(body)

    def update(self, fr):
        for bi, body in enumerate(self.bodies):
            m = Matrix(fr["rigid_R"][bi].tolist()).to_4x4()
            m.translation = Vector(fr["rigid_com"][bi].tolist())
            body.matrix_world = m
