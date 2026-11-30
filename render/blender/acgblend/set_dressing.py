"""The static set: floor, posts, strings, glass tank and glTF props."""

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


def add_posts(cfg):
    """Square timber posts; their tops are where the cloth corners are pinned."""
    posts = cfg["posts"]
    if not posts:
        return
    wood = textured("PostWood", cfg["post_texture"], uv_scale=2.0, box=True)
    side = 0.07
    for k, (x, y, top) in enumerate(posts):
        h = top + 0.04
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, h / 2))
        post = bpy.context.active_object
        post.name = f"Post{k}"
        post.scale = (side, side, h)
        bpy.ops.object.transform_apply(scale=True)
        bev = post.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.006
        bev.segments = 3
        post.data.materials.append(wood)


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


def add_props(cfg):
    for k, prop in enumerate(cfg["props"]):
        import_model(prop["path"], f"Prop{k}").matrix_world = Matrix(prop["matrix"])
