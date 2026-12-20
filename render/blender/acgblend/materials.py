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


def textured(name, tex_dir, uv_scale=1.0, tint=None, roughness=None, box=False, offset=(0.0, 0.0, 0.0)):
    """Principled BSDF fed by Poly Haven maps (diffuse / rough / normal) found in assets/textures/<tex_dir>.

    box=True uses object-space box projection (no UVs needed, e.g. for posts); `offset` shifts the
    texture (so that equal bodies do not all show the same patch of it).
    """
    mat = principled(name)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale,) * 3
    mapping.inputs["Location"].default_value = tuple(offset)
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
    """Mix a translucent lobe into the material's BSDF: thin sheets glow when lit from behind. Colour
    and amount are values or node sockets."""
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
    if isinstance(color, tuple):
        trans.inputs["Color"].default_value = (*color, 1.0)
    else:
        nt.links.new(color, trans.inputs["Color"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    if isinstance(amount, (int, float)):
        mix.inputs["Fac"].default_value = float(amount)
    else:
        nt.links.new(amount, mix.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], nt.nodes["Material Output"].inputs["Surface"])


def painted_wood(name, tex_dir, color, grain=0.4, uv_scale=1.0, offset=(0.0, 0.0, 0.0), roughness=None, **inputs):
    """Paint over wood, for bodies: `color`, darkened by the wood texture's grain by the share `grain`
    (0: opaque paint, 1: a stain that shows the wood fully). The texture is box-projected, so the body
    needs no UVs; its relief stays in the normal map."""
    mat = textured(name, tex_dir, uv_scale=uv_scale, roughness=roughness, box=True, offset=offset)
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    wood = bsdf.inputs["Base Color"].links[0].from_socket
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = grain
    mix.inputs["A"].default_value = (*color, 1.0)
    nt.links.new(wood, mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    for key, value in inputs.items():
        bsdf.inputs[key].default_value = value
    return mat


def cloth_material(c):
    if c["style"] == "latex":
        return latex_material(c)
    return fabric_material(c)


def latex_material(c):
    """Rubber: saturated, glossy (clear coat) and translucent. With "stretched_color" it follows the
    local area stretch (the "stretch" attribute of the cloth, 1 relaxed, 4 for an inflated balloon):
    stretched thin it takes that lighter colour and lets light through ("translucency"), relaxed it
    is thicker, deeper ("color") and nearly opaque. Rubber keeps its volume, so the thickness goes
    as 1 / stretch and the transmitted share as translucency^(4 / stretch) (Beer-Lambert)."""
    mat = principled("Latex", color=c["color"], roughness=c["roughness"] or 0.35,
                     **{"Coat Weight": 0.5, "Coat Roughness": 0.08})
    if not c["stretched_color"]:
        add_translucency(mat, tuple(c["color"]), c["translucency"])
        return mat
    nt = mat.node_tree
    stretch = nt.nodes.new("ShaderNodeAttribute")
    stretch.attribute_name = "stretch"
    thin = nt.nodes.new("ShaderNodeMapRange")  # 0 relaxed .. 1 stretched 4x
    thin.inputs["From Min"].default_value = 1.0
    thin.inputs["From Max"].default_value = 4.0
    nt.links.new(stretch.outputs["Fac"], thin.inputs["Value"])
    color = nt.nodes.new("ShaderNodeMix")
    color.data_type = "RGBA"
    color.inputs["A"].default_value = (*c["color"], 1.0)
    color.inputs["B"].default_value = (*c["stretched_color"], 1.0)
    nt.links.new(thin.outputs["Result"], color.inputs["Factor"])
    nt.links.new(color.outputs["Result"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    depth = nt.nodes.new("ShaderNodeMath")  # thickness relative to the inflated rubber: 4 / stretch
    depth.operation = "DIVIDE"
    depth.inputs[0].default_value = 4.0
    nt.links.new(stretch.outputs["Fac"], depth.inputs[1])
    through = nt.nodes.new("ShaderNodeMath")
    through.operation = "POWER"
    through.inputs[0].default_value = c["translucency"]
    nt.links.new(depth.outputs["Value"], through.inputs[1])
    add_translucency(mat, color.outputs["Result"], through.outputs["Value"])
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


def shadow_pass(mat, tint=(1.0, 1.0, 1.0), diffuse=False):
    """Let shadow rays (and, with diffuse=True, diffuse bounce rays) through the material's surface,
    tinted (grey: it blocks some light). A refractive surface casts a black shadow unless caustics
    are traced, and with refractive caustics off Cycles also drops diffuse rays crossing it, leaving
    submerged cloth and wood without skylight or indirect light."""
    nt = mat.node_tree
    out = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
    surface = out.inputs["Surface"].links[0].from_socket
    path = nt.nodes.new("ShaderNodeLightPath")
    fac = path.outputs["Is Shadow Ray"]
    if diffuse:
        both = nt.nodes.new("ShaderNodeMath")
        both.operation = "MAXIMUM"
        nt.links.new(path.outputs["Is Shadow Ray"], both.inputs[0])
        nt.links.new(path.outputs["Is Diffuse Ray"], both.inputs[1])
        fac = both.outputs["Value"]
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (*tint, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fac, mix.inputs["Fac"])
    nt.links.new(surface, mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def water_material(w):
    """Clear water: a smooth dielectric surface (IOR 1.333) around an absorbing volume.

    With refractive caustics off, a dielectric surface blocks both shadow rays and diffuse bounce
    rays, so by default ("clear") both pass straight through the surface while the volume still
    absorbs them with depth (deep water shades more than a puddle, submerged surfaces keep skylight
    and bounce light, and camera/glossy rays keep full refraction and reflection). "tinted" also
    tints them once per crossing (the old look: thin puddles came out green). "caustics" keeps the
    real surface for shadow/diffuse rays and lets Cycles' MNEE find refracted sun paths.
    """
    mat = bpy.data.materials.new("Water")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.0
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Transmission Weight"].default_value = 1.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if w["shadows"] != "caustics":
        shadow_pass(mat, w["absorption"] if w["shadows"] == "tinted" else (1.0, 1.0, 1.0), diffuse=True)
    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = (*w["absorption"], 1.0)
    vol.inputs["Density"].default_value = w["density"]
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return mat


def glass_material():
    return shadow_pass(principled("Glass", color=(0.97, 0.99, 1.0), roughness=0.02, IOR=1.5,
                                  **{"Transmission Weight": 1.0}))


def adjust_materials(overrides):
    """Apply material_overrides to the imported glTF materials whose names start with `match`:
    hue / saturation / value of the base colour, and roughness and clear-coat values."""
    for o in overrides:
        for mat in bpy.data.materials:
            if not mat.name.startswith(o["match"]) or not mat.use_nodes:
                continue
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
            if bsdf is None:
                continue
            hsv = (o.get("hue_shift", 0.0), o.get("saturation", 1.0), o.get("value", 1.0))
            if hsv != (0.0, 1.0, 1.0):
                base = bsdf.inputs["Base Color"]
                node = nt.nodes.new("ShaderNodeHueSaturation")
                node.inputs["Hue"].default_value = 0.5 + hsv[0] / 360.0  # 0.5 = unchanged
                node.inputs["Saturation"].default_value = hsv[1]
                node.inputs["Value"].default_value = hsv[2]
                if base.is_linked:
                    nt.links.new(base.links[0].from_socket, node.inputs["Color"])
                else:
                    node.inputs["Color"].default_value = base.default_value
                nt.links.new(node.outputs["Color"], base)
            if o.get("roughness") is not None:
                rough = bsdf.inputs["Roughness"]
                for link in list(rough.links):
                    nt.links.remove(link)
                rough.default_value = o["roughness"]
            if o.get("coat"):
                bsdf.inputs["Coat Weight"].default_value = o["coat"]
                bsdf.inputs["Coat Roughness"].default_value = o.get("coat_roughness", 0.05)


def spray_material():
    """A drop of water: clear, smooth, refractive (no volume: drops are a millimetre across), with the
    water's light shadow."""
    return shadow_pass(principled("Spray", color=(1.0, 1.0, 1.0), roughness=0.0, IOR=1.333,
                                  **{"Transmission Weight": 1.0}))


def foam_material(color):
    """Foam: a froth of tiny bubbles, white where it scatters light and partly see-through, with a
    light shadow (it blocks some of the light, not all of it)."""
    return shadow_pass(principled("Foam", color=tuple(color), roughness=0.4, IOR=1.333,
                                  **{"Transmission Weight": 0.6}), (0.6, 0.6, 0.6))


def bubble_material():
    """An air bubble under water. Cycles does not track the medium a ray is in, so the bubble's surface
    gets the relative index of refraction of air in water, 1 / 1.333."""
    return shadow_pass(principled("Bubble", color=(1.0, 1.0, 1.0), roughness=0.0, IOR=1.0 / 1.333,
                                  **{"Transmission Weight": 1.0}))


def speed_material(top=4.0):
    """Particles coloured by their "speed" attribute: deep blue at rest, through cyan, to white at `top`
    m/s (the particle view: water as the simulation sees it)."""
    mat = principled("ParticleWater", roughness=0.3)
    nt = mat.node_tree
    speed = nt.nodes.new("ShaderNodeAttribute")
    speed.attribute_name = "speed"
    scale = nt.nodes.new("ShaderNodeMapRange")
    scale.inputs["From Max"].default_value = top
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.02, 0.10, 0.45, 1.0)
    ramp.color_ramp.elements[1].color = (0.95, 0.97, 1.0, 1.0)
    mid = ramp.color_ramp.elements.new(0.4)
    mid.color = (0.05, 0.50, 0.85, 1.0)
    nt.links.new(speed.outputs["Fac"], scale.inputs["Value"])
    nt.links.new(scale.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return mat
