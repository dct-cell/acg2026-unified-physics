"""Wet surfaces (render/wetmaps.py): the deck and the inside of the tub darken, lose their roughness and
gain a film of water where water has been, and the bodies gain a wet sheen.

The first and last wet times of the maps are float images that the materials read; the shader
computes the wetness at the current time t, which is all a frame changes (a value node):
    wet(t) = [t >= t_first] exp(-max(t - t_last, 0) / dry_time).
(Pixels written into an image between two frames would not reach Cycles, which keeps the scene's
data from frame to frame; a changed node tree does.) Each body's wetness is its "wet" object property.
"""

import json
import math

import bpy
import numpy as np

from acgsim.export import load_frame


NEVER = 1.0e4  # s, first wet time of the texels that never get wet (finite: it is interpolated)


def time_image(name, first, last):
    """The first and last wet times (texel [a, b]: a along the width) as the red and green channels."""
    img = bpy.data.images.new(name, first.shape[0], first.shape[1], alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((first.shape[1], first.shape[0], 4), np.float32)
    rgba[..., 0] = np.where(np.isfinite(first), first, NEVER).T
    rgba[..., 1] = np.where(np.isfinite(last), last, NEVER).T
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    return img


def _math(nt, op, a, b=None):
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = op
    for k, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            node.inputs[k].default_value = v
        else:
            nt.links.new(v, node.inputs[k])
    return node.outputs["Value"]


def make_wet(mat, wet, p, porous=True):
    """Insert the wet look into a material's Principled BSDF, driven by the socket `wet` (0..1):
    darker and smoother (porous surfaces soak water up), flatter bump, and a clear coat of water."""
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    if porous:
        base = bsdf.inputs["Base Color"]
        dark = nt.nodes.new("ShaderNodeMix")
        dark.data_type = "RGBA"
        dark.blend_type = "MULTIPLY"
        nt.links.new(wet, dark.inputs["Factor"])
        if base.is_linked:
            nt.links.new(base.links[0].from_socket, dark.inputs["A"])
        else:
            dark.inputs["A"].default_value = base.default_value
        dark.inputs["B"].default_value = (*(1.0 - p["darken"],) * 3, 1.0)
        nt.links.new(dark.outputs["Result"], base)
        rough = bsdf.inputs["Roughness"]
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "FLOAT"
        nt.links.new(wet, mix.inputs["Factor"])
        if rough.is_linked:
            nt.links.new(rough.links[0].from_socket, mix.inputs["A"])
        else:
            mix.inputs["A"].default_value = rough.default_value
        mix.inputs["B"].default_value = p["roughness"]
        nt.links.new(mix.outputs["Result"], rough)
        normal = bsdf.inputs["Normal"]
        if normal.is_linked and normal.links[0].from_node.bl_idname == "ShaderNodeNormalMap":
            nmap = normal.links[0].from_node
            nt.links.new(_math(nt, "SUBTRACT", 1.0, _math(nt, "MULTIPLY", wet, 0.7)), nmap.inputs["Strength"])
    coat = bsdf.inputs["Coat Weight"]
    dry = coat.default_value if not coat.is_linked else 0.0  # e.g. a varnish from material_overrides
    total = nt.nodes.new("ShaderNodeMath")
    total.operation = "MULTIPLY_ADD"
    total.use_clamp = True
    nt.links.new(wet, total.inputs[0])
    total.inputs[1].default_value = p["coat"]
    total.inputs[2].default_value = dry
    nt.links.new(total.outputs["Value"], coat)
    bsdf.inputs["Coat Roughness"].default_value = 0.04
    bsdf.inputs["Coat IOR"].default_value = 1.333


def wetness_at(nt, image, uv, clock, dry_time):
    """wet(t) from the time image at uv; clock: the current time (beyond the map: as its edge)."""
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    nt.links.new(uv, tex.inputs["Vector"])
    times = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex.outputs["Color"], times.inputs["Color"])
    reached = _math(nt, "GREATER_THAN", clock, times.outputs["Red"])
    since = _math(nt, "MAXIMUM", _math(nt, "SUBTRACT", clock, times.outputs["Green"]), 0.0)
    return _math(nt, "MULTIPLY", reached, _math(nt, "EXPONENT", _math(nt, "MULTIPLY", since, -1.0 / dry_time)))


def deck_wetness(mat, image, m, clock, dry_time):
    """The deck's map is laid out in world x, y."""
    nt = mat.node_tree
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    rel = nt.nodes.new("ShaderNodeVectorMath")
    rel.operation = "SUBTRACT"
    rel.inputs[1].default_value = (m["origin"][0], m["origin"][1], 0.0)
    nt.links.new(geo.outputs["Position"], rel.inputs[0])
    scale = nt.nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = (1.0 / (m["shape"][0] * m["texel"]), 1.0 / (m["shape"][1] * m["texel"]), 0.0)
    nt.links.new(rel.outputs["Vector"], scale.inputs[0])
    return wetness_at(nt, image, scale.outputs["Vector"], clock, dry_time)


def tub_wetness(mat, image, m, clock, dry_time):
    """The tub's map is (angle around its axis, height above its floor), on faces looking at the axis."""
    nt = mat.node_tree
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
    dx = _math(nt, "SUBTRACT", sep.outputs["X"], m["center"][0])
    dy = _math(nt, "SUBTRACT", sep.outputs["Y"], m["center"][1])
    u = _math(nt, "DIVIDE", _math(nt, "ADD", _math(nt, "ARCTAN2", dy, dx), math.pi), 2.0 * math.pi)
    v = _math(nt, "DIVIDE", _math(nt, "SUBTRACT", sep.outputs["Z"], m["z0"]), m["shape"][1] * m["texel"])
    uv = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(u, uv.inputs["X"])
    nt.links.new(v, uv.inputs["Y"])
    wet = wetness_at(nt, image, uv.outputs["Vector"], clock, dry_time)
    nrm = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Normal"], nrm.inputs["Vector"])
    facing = _math(nt, "ADD", _math(nt, "MULTIPLY", nrm.outputs["X"], dx), _math(nt, "MULTIPLY", nrm.outputs["Y"], dy))
    inside = _math(nt, "LESS_THAN", facing, 0.0)
    return _math(nt, "MULTIPLY", wet, inside)


class WetView:
    def __init__(self, cfg, sim_dir, body_objects):
        p = cfg["wet"]
        self.p = p
        self.clocks = []  # the value node holding the current time, in every material with a map
        self.bodies = []
        if not p["enabled"]:
            return
        d = load_frame(sim_dir / p["dir"] / "maps.npz")
        for name in ("deck", "tub"):
            if f"{name}_meta" not in d:
                continue
            m = json.loads(str(d[f"{name}_meta"]))
            first, last = d[f"{name}_first"], d[f"{name}_last"]
            if name == "deck":  # a dry border, so the deck beyond the map is dry
                first, last = (np.pad(a, 1, constant_values=np.inf) for a in (first, last))
                m = {**m, "origin": [o - m["texel"] for o in m["origin"]], "shape": [k + 2 for k in m["shape"]]}
            img = time_image(f"Wet_{name}", first, last)
            mats = [bpy.data.materials.get("Floor")] if name == "deck" else \
                [mt for mt in bpy.data.materials if mt.name.startswith(p["tub_material"])]
            for mat in (mt for mt in mats if mt is not None and mt.use_nodes):
                clock = mat.node_tree.nodes.new("ShaderNodeValue")
                clock.label = "time"
                self.clocks.append(clock)
                wetness = deck_wetness if name == "deck" else tub_wetness
                make_wet(mat, wetness(mat, img, m, clock.outputs["Value"], p["dry_time"]), p)
        self.frames = d["bodies_frames"]
        self.wet = d["bodies_wet"]
        done = set()
        for bi, body in enumerate(body_objects):
            meshes = [o for o in body.children_recursive if o.type == "MESH"]
            self.bodies.append(meshes)
            for o in meshes:
                for slot in o.material_slots:
                    if slot.material and slot.material.use_nodes and slot.material.name not in done:
                        attr = slot.material.node_tree.nodes.new("ShaderNodeAttribute")
                        attr.attribute_type = "OBJECT"
                        attr.attribute_name = "wet"
                        make_wet(slot.material, attr.outputs["Fac"], {**p, "coat": p["body_coat"]}, porous=False)
                        done.add(slot.material.name)

    def update(self, frame, t):
        for clock in self.clocks:
            clock.outputs["Value"].default_value = t
        if self.bodies:
            k = max(int(np.searchsorted(self.frames, frame, side="right")) - 1, 0)
            for bi, meshes in enumerate(self.bodies):
                for o in meshes:
                    o["wet"] = float(self.wet[k, bi]) if frame >= self.frames[0] else 0.0
                    o.update_tag()  # a custom property alone does not tell Cycles the object changed
