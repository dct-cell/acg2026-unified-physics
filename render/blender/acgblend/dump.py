"""A JSON summary of everything the renderer built (render.py --dump-scene).

Comparing the summaries of two versions of the renderer shows exactly what a change did to the
scene (objects, transforms, modifiers, materials and their node graphs, Cycles and colour
settings) without rendering a single image.
"""

import json
from pathlib import Path

import bpy
import numpy as np

_SKIP_PROPS = {"rna_type", "name", "label", "location", "width", "height", "dimensions", "select",
               "show_options", "show_preview", "show_texture", "hide", "mute", "parent", "type", "inputs",
               "outputs", "internal_links", "use_custom_color", "color", "bl_idname", "bl_label",
               "bl_description", "bl_icon", "bl_static_type", "bl_width_default", "bl_width_min",
               "bl_width_max", "bl_height_default", "bl_height_min", "bl_height_max", "width_hidden"}
_SKIP_MODIFIER_PROPS = {"rna_type", "show_viewport", "show_render", "show_in_editmode", "show_on_cage",
                        "show_expanded", "is_active", "is_override_data", "use_pin_to_last", "persistent_uid"}


def _plain(value):
    """JSON-friendly, rounded copy of an RNA value (vectors, colours, matrices, enums)."""
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, bpy.types.ID):
        return value.name  # datablock (image, material, ...)
    if isinstance(value, bpy.types.bpy_struct):
        return value.bl_rna.identifier  # nested struct (colour ramp, image user, ...): its type only
    try:
        return [_plain(v) for v in value]
    except TypeError:
        return str(value)


def _node_tree(nt):
    nodes = []
    for node in nt.nodes:
        props = {p.identifier: _plain(getattr(node, p.identifier)) for p in node.bl_rna.properties
                 if p.identifier not in _SKIP_PROPS and p.type in {"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM", "POINTER"}}
        if node.bl_idname == "ShaderNodeValToRGB":
            props["ramp"] = [(_plain(e.position), _plain(e.color)) for e in node.color_ramp.elements]
        inputs = {s.identifier: _plain(s.default_value) for s in node.inputs
                  if not s.is_linked and hasattr(s, "default_value")}
        nodes.append({"name": node.name, "type": node.bl_idname, "props": props, "inputs": inputs})
    links = sorted([f"{l.from_node.name}.{l.from_socket.identifier} -> {l.to_node.name}.{l.to_socket.identifier}"
                    for l in nt.links])
    return {"nodes": sorted(nodes, key=lambda n: n["name"]), "links": links}


def _object(ob):
    entry = {"type": ob.type, "parent": ob.parent.name if ob.parent else None,
             "caustics": [ob.cycles.is_caustics_caster, ob.cycles.is_caustics_receiver],
             "matrix_world": _plain([list(r) for r in ob.matrix_world]),
             "materials": [s.material.name if s.material else None for s in ob.material_slots],
             "modifiers": [{"type": m.type, **{p.identifier: _plain(getattr(m, p.identifier))
                                               for p in m.bl_rna.properties
                                               if p.type in {"BOOLEAN", "INT", "FLOAT", "ENUM"}
                                               and p.identifier not in _SKIP_MODIFIER_PROPS}}
                           for m in ob.modifiers]}
    if ob.type == "MESH":
        me = ob.data
        co = np.empty(3 * len(me.vertices), np.float64)
        me.vertices.foreach_get("co", co)
        entry["mesh"] = {"vertices": len(me.vertices), "polygons": len(me.polygons),
                         "co_sum": round(float(co.sum()), 3), "attributes": sorted(a.name for a in me.attributes),
                         "uv_layers": [u.name for u in me.uv_layers]}
    elif ob.type == "LIGHT":
        entry["light"] = {k: _plain(getattr(ob.data, k)) for k in ("type", "energy", "color", "angle")}
        entry["light"]["caustics"] = ob.data.cycles.is_caustics_light
    elif ob.type == "CAMERA":
        cam = ob.data
        entry["camera"] = {"lens": _plain(cam.lens), "sensor_width": _plain(cam.sensor_width),
                           "dof": cam.dof.use_dof, "fstop": _plain(cam.dof.aperture_fstop),
                           "focus_distance": _plain(cam.dof.focus_distance)}
    return entry


def dump_scene(path):
    bpy.context.view_layer.update()  # matrix_world is only up to date after an evaluation
    sc = bpy.context.scene
    cy = sc.cycles
    out = {
        "render": {k: _plain(getattr(sc.render, k)) for k in ("engine", "resolution_x", "resolution_y", "fps",
                                                               "use_persistent_data", "film_transparent",
                                                               "use_motion_blur", "motion_blur_shutter")},
        "frame": sc.frame_current,
        "cycles": {p.identifier: _plain(getattr(cy, p.identifier)) for p in cy.bl_rna.properties
                   if p.type in {"BOOLEAN", "INT", "FLOAT", "ENUM"} and p.identifier != "rna_type"},
        "view": {k: _plain(getattr(sc.view_settings, k)) for k in ("view_transform", "look", "exposure", "gamma")},
        "world": _node_tree(sc.world.node_tree),
        "objects": {ob.name: _object(ob) for ob in sorted(bpy.data.objects, key=lambda o: o.name)},
        "materials": {m.name: _node_tree(m.node_tree) for m in bpy.data.materials if m.use_nodes},
        "images": {i.name: [i.filepath, i.colorspace_settings.name] for i in bpy.data.images},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"[render] scene summary -> {path}")
