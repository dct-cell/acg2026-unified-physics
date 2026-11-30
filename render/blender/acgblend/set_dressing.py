"""The set: floor, posts, strings, glass tank and glTF props (which may move, e.g. a watering can)."""

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .common import ROOT, link
from .materials import cloth_material, glass_material, principled, textured


def add_floor(cfg):
    f = cfg["floor"]
    if not f:
        return
    bpy.ops.mesh.primitive_plane_add(size=f["size"], location=(0.0, 0.0, f.get("z", 0.0)))
    obj = bpy.context.active_object
    obj.name = "Floor"
    obj.data.materials.append(textured("Floor", f["texture"], uv_scale=f["size"] / f.get("scale", 1.0)))


POST_SIDE = 0.07  # m, square timber


def post_positions(cfg):
    """[x, y, top] of the posts: at the cloth corners they hold ("posts"), or with "rigging" moved
    outwards (away from the middle of all posts) by its offset, the corner hanging from a rope."""
    posts = np.asarray(cfg["posts"], float).reshape(-1, 3)
    if cfg["rigging"] and len(posts):
        out = posts[:, :2] - posts[:, :2].mean(0)
        posts[:, :2] += cfg["rigging"]["offset"] * out / np.linalg.norm(out, axis=1, keepdims=True)
    return posts


def rope_material():
    return principled("Rope", color=(0.55, 0.45, 0.32), roughness=0.9, **{"Sheen Weight": 0.5})


def rope_curve(name, points, radius, cyclic=False):
    """A rope: a poly curve through the points with a round bevel."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 3
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for pt, co in zip(spline.points, points):
        pt.co = (*co, 1.0)
    spline.use_cyclic_u = cyclic
    obj = link(bpy.data.objects.new(name, curve))
    return obj


def add_posts(cfg):
    """Square timber posts with a bevelled cap; with "rigging" a lashing of rope just below the top
    of each (where the rope to its corner is tied, see dynamic.Rigging)."""
    posts = post_positions(cfg)
    if not len(posts):
        return
    wood = textured("PostWood", cfg["post_texture"], uv_scale=2.0, box=True)
    rope = rope_material()
    for k, (x, y, top) in enumerate(posts):
        h = top + 0.04
        for name, z, side, height, bevel in ((f"Post{k}", h / 2, POST_SIDE, h, 0.006),
                                             (f"PostCap{k}", h + 0.009, POST_SIDE + 0.016, 0.018, 0.004)):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, z))
            obj = bpy.context.active_object
            obj.name = name
            obj.scale = (side, side, height)
            bpy.ops.object.transform_apply(scale=True)
            bev = obj.modifiers.new("Bevel", "BEVEL")
            bev.width = bevel
            bev.segments = 3
            obj.data.materials.append(wood)
        if cfg["rigging"]:
            r = cfg["rigging"]["rope"]
            half = POST_SIDE / 2 + r
            square = [(x + sx * half, y + sy * half) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            for j in range(3):  # three turns of rope round the post
                z = top - 0.012 + (j - 1) * 2.1 * r
                rope_curve(f"Lashing{k}_{j}", [(px, py, z) for px, py in square], r, cyclic=True).data.materials.append(rope)


def add_strings(cfg):
    """Twine from `bottom` up to `top` (a cylinder), optionally with a knot of the cloth's material."""
    twine = principled("Twine", color=(0.62, 0.52, 0.38), roughness=0.85, **{"Sheen Weight": 0.4})
    for k, st in enumerate(cfg["strings"]):
        a, b = Vector(st["bottom"]), Vector(st["top"])
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=st["radius"], depth=(b - a).length,
                                            location=(a + b) / 2)
        obj = bpy.context.active_object
        obj.name = f"String{k}"
        obj.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
        obj.data.materials.append(twine)
        if st.get("knot", 0.0) > 0.0:
            bpy.ops.mesh.primitive_uv_sphere_add(radius=st["knot"], location=a, segments=24, ring_count=12)
            knot = bpy.context.active_object
            knot.name = f"Knot{k}"
            knot.scale = (1.0, 1.0, 1.3)
            bpy.ops.object.shade_smooth()
            knot.data.materials.append(cloth_material(cfg["cloth"]))


def add_glass_tank(meta):
    tank = next((c for c in meta["colliders"] if c["name"] == "tank"), None)
    if tank is None:
        return
    (cx, cy, cz), (hx, hy, hz) = tank["a"], tank["b"]
    t = 0.008
    mat = glass_material()
    panes = [((cx, cy, cz - hz - t / 2), (2 * hx + 2 * t, 2 * hy + 2 * t, t)),
             ((cx - hx - t / 2, cy, cz), (t, 2 * hy + 2 * t, 2 * hz)),
             ((cx + hx + t / 2, cy, cz), (t, 2 * hy + 2 * t, 2 * hz)),
             ((cx, cy - hy - t / 2, cz), (2 * hx, t, 2 * hz)),
             ((cx, cy + hy + t / 2, cz), (2 * hx, t, 2 * hz))]
    for k, (loc, dims) in enumerate(panes):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        o = bpy.context.active_object
        o.name = f"Glass{k}"
        o.scale = dims
        bev = o.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.0015
        bev.segments = 2
        o.data.materials.append(mat)


def import_model(rel_path, name):
    """Import a glTF asset and return an empty that carries all of its root objects."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(ROOT / rel_path))
    imported = set(bpy.data.objects) - before
    holder = link(bpy.data.objects.new(name, None))
    for o in imported:
        if o.parent is None:
            o.parent = holder
        if o.type == "MESH":
            o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), dtype=bool))
    return holder


def loose_parts(n, edges):
    """Label of the loose part of each of n vertices (connected through edges), as Blender's "select
    linked": the importer keeps vertices with different UVs apart, so these are the UV islands of an
    asset (its separately modelled pieces)."""
    label = np.arange(n)
    while True:  # propagate the smallest label along the edges, with pointer jumping
        new = label.copy()
        m = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        np.minimum.at(new, edges[:, 0], m)
        np.minimum.at(new, edges[:, 1], m)
        new = new[new]
        if np.array_equal(new, label):
            return label
        label = new


def remove_parts(holder, lo, hi):
    """Delete the loose parts of the holder's meshes that reach into the box lo..hi (model
    coordinates: the holder is still at the origin), e.g. the rose of a watering can."""
    import bmesh

    bpy.context.view_layer.update()
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    for obj in holder.children_recursive:
        if obj.type != "MESH":
            continue
        me = obj.data
        co = np.empty(3 * len(me.vertices))
        me.vertices.foreach_get("co", co)
        M = np.array(obj.matrix_world)
        pos = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        edges = np.empty(2 * len(me.edges), np.int64)
        me.edges.foreach_get("vertices", edges)
        label = loose_parts(len(pos), edges.reshape(-1, 2))
        inside = np.all((pos >= lo) & (pos <= hi), axis=1)
        doomed = np.nonzero(np.isin(label, label[inside]))[0]
        if len(doomed):
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[i] for i in doomed], context="VERTS")
            bm.to_mesh(me)
            bm.free()
            print(f"[render] {obj.name}: removed {len(doomed)} of {len(pos)} vertices")


class Props:
    """The scene's props (render settings "props"): glTF assets placed by a matrix, or moving through
    keys [{"time", "matrix"}] (a watering can tipped to pour). "remove" deletes the loose parts of
    an asset that reach into a box [lo, hi] in model coordinates."""

    def __init__(self, cfg):
        self.moving = []  # (holder, key times, key matrices)
        for k, prop in enumerate(cfg["props"]):
            holder = import_model(prop["path"], f"Prop{k}")
            if prop.get("remove"):
                remove_parts(holder, *prop["remove"])
            holder.matrix_world = Matrix(prop["matrix"])
            if prop.get("keys"):
                holder.rotation_mode = "QUATERNION"
                times = np.array([key["time"] for key in prop["keys"]], float)
                self.moving.append((holder, times, [Matrix(key["matrix"]) for key in prop["keys"]]))

    @staticmethod
    def at(times, mats, t):
        """The matrix at time t: location, rotation (slerp) and scale interpolated between keys."""
        k = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1)) if len(times) > 1 else 0
        if k == 0:
            return mats[0]
        a = float(np.clip((t - times[k - 1]) / (times[k] - times[k - 1]), 0.0, 1.0))
        (l0, r0, s0), (l1, r1, s1) = mats[k - 1].decompose(), mats[k].decompose()
        return Matrix.LocRotScale(l0.lerp(l1, a), r0.slerp(r1, a), s0.lerp(s1, a))

    def pose(self, t):
        for holder, times, mats in self.moving:
            holder.matrix_world = self.at(times, mats, t)

    def keyframe(self, frame_times):
        """Motion blur: [(scene frame, time)] become linear keyframes of every moving prop."""
        for holder, times, mats in self.moving:
            holder.animation_data_clear()
            for frame, t in frame_times:
                holder.matrix_world = self.at(times, mats, t)
                for path in ("location", "rotation_quaternion", "scale"):
                    holder.keyframe_insert(path, frame=frame)
            for fc in holder.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
