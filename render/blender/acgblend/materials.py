"""Materials: Poly Haven textured PBR, fabric (stripes, weave, wetness), latex, water and glass."""

import bpy

from .common import ASSETS


def principled(name, color=(0.8, 0.8, 0.8), roughness=0.5, metallic=0.0, **inputs):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Metallic"].default_value = metallic
    for k, v in inputs.items():
        b.inputs[k].default_value = v
    return mat


def textured(name, tex_dir, uv_scale=1.0, tint=None, roughness=None, box=False):
    """Principled BSDF fed by Poly Haven maps (diffuse / rough / normal) found in assets/textures/<tex_dir>.

    box=True uses object-space box projection (no UVs needed, e.g. for posts).
    """
    mat = principled(name)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale,) * 3
    nt.links.new(coord.outputs["Object" if box else "UV"], mapping.inputs["Vector"])
    d = ASSETS / "textures" / tex_dir
    files = {f.stem: f for f in d.iterdir()}

    def tex(key, non_color):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(files[key]), check_existing=True)
        if non_color:
            node.image.colorspace_settings.name = "Non-Color"
        if box:
            node.projection = "BOX"
            node.projection_blend = 0.2
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node

    color = tex("diffuse", False).outputs["Color"]
    if tint is not None:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(color, mix.inputs["A"])
        color = mix.outputs["Result"]
    nt.links.new(color, bsdf.inputs["Base Color"])
    if roughness is not None:
        bsdf.inputs["Roughness"].default_value = roughness
    elif "rough" in files:
        nt.links.new(tex("rough", True).outputs["Color"], bsdf.inputs["Roughness"])
    if "normal" in files:
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex("normal", True).outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def add_translucency(mat, color, amount):
    """Mix a translucent lobe into the material's BSDF: thin sheets glow when lit from behind."""
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    if isinstance(color, tuple):
        trans.inputs["Color"].default_value = (*color, 1.0)
    else:
        nt.links.new(color, trans.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = amount
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])


def cloth_material(c):
    if c["style"] == "latex":
        return latex_material(c)
    return fabric_material(c)


def latex_material(c):
    """Stretched rubber: saturated, glossy (clear coat) and slightly translucent."""
    mat = principled("Latex", color=c["color"], roughness=c["roughness"] or 0.35,
                     **{"Coat Weight": 0.5, "Coat Roughness": 0.08})
    add_translucency(mat, tuple(c["color"]), c["translucency"])
    return mat


def fabric_material(c):
    """Fabric: weave from a texture (bump / roughness), colour from the texture or procedural stripes,
    a little translucency for backlight, and a 'wet' vertex attribute that darkens it and adds a coat."""
    mat = textured("Cloth", c["texture"], uv_scale=c["uv_scale"], tint=c["tint"], roughness=c["roughness"])
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Sheen Weight"].default_value = c["sheen"]
    bsdf.inputs["Sheen Roughness"].default_value = 0.5
    color = bsdf.inputs["Base Color"].links[0].from_socket
    if c.get("stripes"):
        # stripes across the sheet (u direction): a constant colour ramp on fract(u * repeats)
        uv = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
        rep = nt.nodes.new("ShaderNodeMath")
        rep.operation = "MULTIPLY"
        rep.inputs[1].default_value = c.get("stripe_repeats", 3.0)
        nt.links.new(sep.outputs["X"], rep.inputs[0])
        frac = nt.nodes.new("ShaderNodeMath")
        frac.operation = "FRACT"
        nt.links.new(rep.outputs["Value"], frac.inputs[0])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "CONSTANT"
        stops = c["stripes"]  # [[position, (r, g, b)], ...]
        while len(ramp.color_ramp.elements) < len(stops):
            ramp.color_ramp.elements.new(0.5)
        for el, (pos, col) in zip(ramp.color_ramp.elements, stops):
            el.position = pos
            el.color = (*col, 1.0)
        nt.links.new(frac.outputs["Value"], ramp.inputs["Fac"])
        grey = nt.nodes.new("ShaderNodeHueSaturation")  # keep only the weave's brightness variation
        grey.inputs["Saturation"].default_value = 0.0
        grey.inputs["Value"].default_value = c.get("weave_gain", 1.4)
        nt.links.new(color, grey.inputs["Color"])
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(ramp.outputs["Color"], mix.inputs["A"])
        nt.links.new(grey.outputs["Color"], mix.inputs["B"])
        color = mix.outputs["Result"]
        nt.links.new(color, bsdf.inputs["Base Color"])
    if c["wet_darken"] > 0.0:
        wet = nt.nodes.new("ShaderNodeAttribute")
        wet.attribute_name = "wet"
        dark = nt.nodes.new("ShaderNodeMix")
        dark.data_type = "RGBA"
        dark.blend_type = "MULTIPLY"
        nt.links.new(wet.outputs["Fac"], dark.inputs["Factor"])
        nt.links.new(color, dark.inputs["A"])
        dark.inputs["B"].default_value = (*(1.0 - c["wet_darken"],) * 3, 1.0)
        color = dark.outputs["Result"]
        nt.links.new(color, bsdf.inputs["Base Color"])
        coat = nt.nodes.new("ShaderNodeMath")
        coat.operation = "MULTIPLY"
        coat.inputs[1].default_value = 0.4
        nt.links.new(wet.outputs["Fac"], coat.inputs[0])
        nt.links.new(coat.outputs["Value"], bsdf.inputs["Coat Weight"])
        bsdf.inputs["Coat Roughness"].default_value = 0.15
    if c["translucency"] > 0.0:
        add_translucency(mat, color, c["translucency"])
    return mat


def water_material(w):
    mat = bpy.data.materials.new("Water")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    # Shadow rays pass straight through (tinted): bright, caustic-like light below the water instead
    # of the black shadow a refractive surface casts when caustics are off.
    path = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (*w["absorption"], 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Shadow Ray"], mix.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = (*w["absorption"], 1.0)
    vol.inputs["Density"].default_value = w["density"]
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def glass_material():
    mat = principled("Glass", color=(0.97, 0.99, 1.0), roughness=0.02, IOR=1.5)
    nt = mat.node_tree
    nt.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 1.0
    path = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Shadow Ray"], mix.inputs["Fac"])
    nt.links.new(nt.nodes["Principled BSDF"].outputs["BSDF"], mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])
    return mat
