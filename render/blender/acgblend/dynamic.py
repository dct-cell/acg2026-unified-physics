"""Objects that change every frame: the water surface, whitewater, cloth sheets and rigid bodies."""

import bpy
import numpy as np
from mathutils import Matrix, Vector

from acgsim.export import load_frame, read_ply

from .common import link, set_geometry
from .materials import (bubble_material, cloth_material, foam_material, principled, spray_material,
                        water_material)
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
            if "velocity" in m and len(m["vertices"]):
                set_velocity(self.obj.data, m["velocity"])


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
        if f"cloth{self.ci}_v" in fr:
            set_velocity(self.mesh, fr[f"cloth{self.ci}_v"])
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
            body.matrix_world = self.pose(fr, bi)

    @staticmethod
    def pose(fr, bi):
        m = Matrix(fr["rigid_R"][bi].tolist()).to_4x4()
        m.translation = Vector(fr["rigid_com"][bi].tolist())
        return m

    def keyframe(self, poses):
        """Motion blur: [(scene frame, frame data)] become linear keyframes of every body."""
        for bi, body in enumerate(self.bodies):
            body.animation_data_clear()
            body.rotation_mode = "QUATERNION"
            for frame, fr in poses:
                loc, rot, _ = self.pose(fr, bi).decompose()
                body.location, body.rotation_quaternion = loc, rot
                body.keyframe_insert("location", frame=frame)
                body.keyframe_insert("rotation_quaternion", frame=frame)
            for fc in body.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"


def points_object(name, material, scale):
    """A mesh of loose vertices drawn as spheres: geometry nodes turn the vertices into points of
    radius scale * attribute "size" (Cycles renders points as true spheres, and uses their "velocity"
    attribute for motion blur)."""
    obj = link(bpy.data.objects.new(name, bpy.data.meshes.new(name)))
    ng = bpy.data.node_groups.new(f"{name}Points", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = ng.nodes, ng.links
    g_in, g_out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    to_points = nodes.new("GeometryNodeMeshToPoints")
    size = nodes.new("GeometryNodeInputNamedAttribute")
    size.data_type = "FLOAT"
    size.inputs["Name"].default_value = "size"
    mul = nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = scale
    set_mat = nodes.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = material
    links.new(g_in.outputs["Geometry"], to_points.inputs["Mesh"])
    links.new(size.outputs["Attribute"], mul.inputs[0])
    links.new(mul.outputs["Value"], to_points.inputs["Radius"])
    links.new(to_points.outputs["Points"], set_mat.inputs["Geometry"])
    links.new(set_mat.outputs["Geometry"], g_out.inputs["Geometry"])
    obj.modifiers.new("Points", "NODES").node_group = ng
    return obj


def set_velocity(mesh, velocity):
    """Per-vertex velocity (m/s) in the attribute Cycles reads for motion blur of deforming geometry."""
    attr = mesh.attributes.get("velocity") or mesh.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", np.ascontiguousarray(velocity, np.float32).ravel())


def set_points(mesh, x, size, velocity):
    mesh.clear_geometry()
    if len(x):
        mesh.vertices.add(len(x))
        mesh.vertices.foreach_set("co", np.ascontiguousarray(x, np.float32).ravel())
        mesh.attributes.new("size", "FLOAT", "POINT").data.foreach_set("value", np.ascontiguousarray(size, np.float32))
        mesh.attributes.new("velocity", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", np.ascontiguousarray(velocity, np.float32).ravel())
    mesh.update()


class WhitewaterView:
    """Spray, foam and bubbles of render/whitewater.py, and the droplets reconstruction took out of the
    water surface (drawn like spray, with the volume of one particle)."""

    KINDS = (("Spray", 0), ("Foam", 1), ("Bubbles", 2))

    def __init__(self, cfg, sim_dir, mesh_dir, radius):
        ww = cfg["whitewater"]
        self.dir = sim_dir / ww["dir"] if ww["enabled"] else None
        self.mesh_dir = mesh_dir if cfg["droplets"] else None
        self.drop_radius = radius * (6.0 / np.pi) ** (1.0 / 3.0)  # sphere of the particle's volume (2r)^3
        spray = spray_material() if self.dir or self.mesh_dir else None
        self.objects = {}
        if self.dir:
            mats = {"Spray": spray, "Foam": foam_material(ww["foam_color"]), "Bubbles": bubble_material()}
            self.objects = {name: points_object(name, mats[name], ww["size_scale"]) for name, _ in self.KINDS}
        self.drops = points_object("Droplets", spray, 1.0) if self.mesh_dir else None

    def update(self, frame):
        if self.dir:
            path = self.dir / f"{frame:05d}.npz"
            d = load_frame(path) if path.exists() else None
            for name, kind in self.KINDS:
                sel = d["kind"] == kind if d is not None else None
                if d is None or not sel.any():
                    set_points(self.objects[name].data, [], [], [])
                else:
                    set_points(self.objects[name].data, d["x"][sel], d["size"][sel], d["v"][sel])
        if self.drops:
            path = self.mesh_dir / f"drops_{frame:05d}.npz"
            d = load_frame(path) if path.exists() else None
            if d is None or not len(d["x"]):
                set_points(self.drops.data, [], [], [])
            else:
                set_points(self.drops.data, d["x"], np.full(len(d["x"]), self.drop_radius, np.float32), d["v"])
