"""Objects that change every frame: the water surface, whitewater, cloth sheets and rigid bodies."""

import bpy
import numpy as np
from mathutils import Matrix, Vector

from acgsim.export import load_frame, read_ply

from .common import link, set_geometry
from .materials import (bubble_material, cloth_material, foam_material, painted_wood, principled, speed_material,
                        spray_material,
                        water_material)
from .layout import POST_SIDE, post_positions
from .set_dressing import import_model, rope_curve, rope_material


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


def triangle_areas(x, tris):
    return 0.5 * np.linalg.norm(np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]), axis=1)


class ClothView:
    """A cloth as a mesh with thickness. Latex also gets its local area stretch (attribute "stretch",
    for its material). Its shell keeps the relaxed rubber's thickness even where the real one is
    stretched thinner: the water surface is reconstructed just inside the latex, and a thinner shell
    would let it show through."""

    def __init__(self, ci, tris, x0, c, pre_tension=1.0):
        self.ci = ci
        self.tris = tris
        self.n_alive = len(tris)
        self.mesh = bpy.data.meshes.new(f"Cloth{ci}")
        set_geometry(self.mesh, x0, tris)
        self._planar_uv(x0, tris)
        self.obj = link(bpy.data.objects.new(f"Cloth{ci}", self.mesh))
        self.mesh.materials.append(cloth_material(c))
        self.solidify = self.obj.modifiers.new("Solidify", "SOLIDIFY")
        self.solidify.thickness = c["thickness"]
        self.solidify.offset = 0.0
        self.latex = c["style"] == "latex"
        if self.latex:  # the rubber's rest shape is the initial one scaled by pre_tension
            self.rest_area = triangle_areas(np.asarray(x0, np.float64), tris) * pre_tension ** 2
        self._attributes()
        sub = self.obj.modifiers.new("Subdivision", "SUBSURF")
        sub.levels = sub.render_levels = 1
        # no projection onto the limit surface: invisible on sheets this fine, and OpenSubdiv's limit
        # evaluation takes minutes on the 1 mm hammock (720k triangles) and aborts once it is solidified
        sub.use_limit_surface = False

    def _attributes(self):
        """Per-vertex data of the material (rebuilding the geometry drops it)."""
        self.mesh.attributes.new("wet", "FLOAT", "POINT")
        if self.latex:
            self.mesh.attributes.new("stretch", "FLOAT", "POINT")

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
            self._attributes()
        else:
            self.mesh.vertices.foreach_set("co", np.ascontiguousarray(x, np.float32).ravel())
        if self.latex:
            self._stretch(np.asarray(x, np.float64), alive.astype(bool))
        if f"cloth{self.ci}_wet" in fr:
            self.mesh.attributes["wet"].data.foreach_set("value", np.ascontiguousarray(fr[f"cloth{self.ci}_wet"]))
        if f"cloth{self.ci}_v" in fr:
            set_velocity(self.mesh, fr[f"cloth{self.ci}_v"])
        self.mesh.update()

    def _stretch(self, x, alive):
        """Area stretch at every vertex (over its intact triangles, area weighted), for the material."""
        tris = self.tris[alive]
        now = np.bincount(tris.ravel(), np.repeat(triangle_areas(x, tris), 3), minlength=len(x))
        rest = np.bincount(tris.ravel(), np.repeat(self.rest_area[alive], 3), minlength=len(x))
        stretch = np.where(rest > 0.0, now / np.maximum(rest, 1e-15), 1.0)
        self.mesh.attributes["stretch"].data.foreach_set("value", stretch.astype(np.float32))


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
                if rm.get("material"):
                    m = rm["material"]
                    if m.get("texture"):  # painted wood: the texture's grain under the colour
                        shift = np.random.default_rng(bi).uniform(0.0, 1.0, 3)  # another patch per body
                        mat = painted_wood(rm["name"], m["texture"], tuple(m["color"]), grain=m.get("grain", 0.4),
                                           uv_scale=m.get("uv_scale", 1.0), offset=shift,
                                           roughness=m.get("roughness"), **m.get("inputs", {}))
                    else:
                        mat = principled(rm["name"], color=tuple(m["color"]), roughness=m.get("roughness", 0.5),
                                         metallic=m.get("metallic", 0.0), **m.get("inputs", {}))
                    if m.get("bevel"):    # worn edges catch the light; a perfect cube looks drawn
                        bevel = obj.modifiers.new("Bevel", "BEVEL")
                        bevel.width, bevel.segments = m["bevel"], 3
                        bevel.limit_method, bevel.angle_limit = "ANGLE", 0.6
                        bevel.harden_normals = True
                        for poly in mesh.polygons:
                            poly.use_smooth = True
                else:
                    light = rm.get("density", 500) < 1000
                    mat = principled(rm["name"], color=(0.55, 0.36, 0.18) if light else (0.6, 0.6, 0.62),
                                     roughness=0.35 if light else 0.25, metallic=0.0 if light else 1.0)
                obj.data.materials.append(mat)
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


class Rigging:
    """Hammock rigging (render settings "rigging"): a steel ring through each held corner of the
    first cloth and a rope from it to the lashing on its post. A corner that slips off (moves away
    from its post) takes its ring along; the rope's end then hangs from the post."""

    def __init__(self, cfg, meta):
        r = cfg["rigging"]
        self.radius, self.ring_radius = r["rope"], r["ring"]
        posts = post_positions(cfg)
        cloth = meta["cloths"][0]
        pinned = np.asarray(cloth["pinned"], int)
        x0 = np.asarray(cloth["vertices"], float)[pinned]
        middle = posts[:, :2].mean(0)
        inward = middle - posts[:, :2]
        inward /= np.linalg.norm(inward, axis=1, keepdims=True)
        # each post holds the pinned vertex that lies in its direction, seen from the middle
        angle = lambda v: np.arctan2(v[:, 1], v[:, 0])  # noqa: E731
        gap = np.abs(np.angle(np.exp(1j * (angle(posts[:, :2] - middle)[:, None] - angle(x0[:, :2] - middle)[None]))))
        self.corners = pinned[np.argmin(gap, axis=1)]
        self.anchors = np.column_stack([posts[:, :2] + inward * (POST_SIDE / 2), posts[:, 2] - 0.012])
        self.length = np.linalg.norm(np.column_stack([inward * (r["offset"] - POST_SIDE / 2),
                                                      np.full(len(posts), 0.012)]), axis=1)
        steel = principled("Steel", color=(0.62, 0.62, 0.64), roughness=0.3, metallic=1.0)
        rope = rope_material()
        self.rings, self.ropes = [], []
        for k in range(len(posts)):
            bpy.ops.mesh.primitive_torus_add(major_radius=self.ring_radius, minor_radius=0.0032,
                                             major_segments=32, minor_segments=10)
            ring = bpy.context.active_object
            ring.name = f"Ring{k}"
            ring.rotation_mode = "QUATERNION"
            bpy.ops.object.shade_smooth()
            ring.data.materials.append(steel)
            self.rings.append(ring)
            line = rope_curve(f"Rope{k}", [self.anchors[k], self.anchors[k]], self.radius)
            line.data.materials.append(rope)
            self.ropes.append(line)

    def poses(self, x):
        """Ring location and orientation and the rope's ends, per post, for cloth positions x."""
        out = []
        for corner, anchor, length in zip(self.corners, self.anchors, self.length):
            p = np.asarray(x[corner], float)
            d = anchor - p
            dist = np.linalg.norm(d)
            held = dist < 1.5 * length + self.ring_radius
            towards = d / max(dist, 1e-9)
            centre = p + towards * 0.5 * self.ring_radius  # the ring passes through the corner
            axis = np.cross(towards, (0.0, 0.0, 1.0))  # its plane holds the pull and the vertical
            axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-6 else np.array([1.0, 0.0, 0.0])
            rope = (centre + towards * self.ring_radius, anchor) if held else (anchor - (0.0, 0.0, length), anchor)
            out.append((centre, Vector(axis).to_track_quat("Z", "Y"), rope))
        return out

    def update(self, fr):
        for ring, line, (centre, rot, (a, b)) in zip(self.rings, self.ropes, self.poses(fr["cloth0_x"])):
            ring.location, ring.rotation_quaternion = Vector(centre), rot
            for pt, co in zip(line.data.splines[0].points, (a, b)):
                pt.co = (*co, 1.0)

    def keyframe(self, frames):
        """Motion blur: [(scene frame, frame data)] become linear keyframes of the rings."""
        for k, ring in enumerate(self.rings):
            ring.animation_data_clear()
            for frame, fr in frames:
                centre, rot, _ = self.poses(fr["cloth0_x"])[k]
                ring.location, ring.rotation_quaternion = Vector(centre), rot
                ring.keyframe_insert("location", frame=frame)
                ring.keyframe_insert("rotation_quaternion", frame=frame)
            for fc in ring.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"


class ParticleView:
    """The simulation itself (render settings "view": "particles"), for comparing it with the render:
    every particle a sphere of its radius; the water coloured by its speed (deep blue at rest to white
    at 4 m/s), cloth orange, the bodies red."""

    def __init__(self, meta):
        self.r = meta["radius"]
        self.water = points_object("ParticleWater", speed_material(), 1.0)
        self.cloth = points_object("ParticleCloth", principled("ParticleCloth", color=(0.85, 0.32, 0.05),
                                                               roughness=0.5), 1.0)
        self.bodies = points_object("ParticleBodies", principled("ParticleBodies", color=(0.7, 0.04, 0.04),
                                                                 roughness=0.4), 1.0)
        self.points = [np.asarray(b.get("points", b["vertices"]), np.float64) for b in meta["rigids"]]

    def update(self, fr):
        x = fr.get("fluid_x")
        if x is not None:
            v = fr["fluid_v"]
            set_points(self.water.data, x, np.full(len(x), self.r), v)
            self.water.data.attributes.new("speed", "FLOAT", "POINT").data.foreach_set(
                "value", np.linalg.norm(v, axis=1).astype(np.float32))
            self.water.data.update()
        keys = sorted(k for k in fr if k.startswith("cloth") and k.endswith("_x"))
        if keys:
            cx = np.concatenate([fr[k] for k in keys])
            cv = np.concatenate([fr.get(k[:-2] + "_v", np.zeros_like(fr[k])) for k in keys])
            set_points(self.cloth.data, cx, np.full(len(cx), self.r), cv)
        if self.points:
            bx = np.concatenate([com + pts @ R.T for com, R, pts in zip(fr["rigid_com"], fr["rigid_R"], self.points)])
            set_points(self.bodies.data, bx, np.full(len(bx), self.r), np.zeros_like(bx))
