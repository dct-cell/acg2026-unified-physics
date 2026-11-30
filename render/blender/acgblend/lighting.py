"""Cycles settings, colour management and the world: HDRI with its sun replaced by a sun lamp."""

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .common import ASSETS, link


def setup_cycles(args, cfg):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y = args.res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "16"
    cy = sc.cycles
    cy.samples = args.samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = cfg["cycles"]["adaptive_threshold"]
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.denoising_use_gpu = True
    cy.max_bounces = 24
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 8
    cy.transmission_bounces = 24
    cy.transparent_max_bounces = 16
    cy.caustics_reflective = False   # path-traced caustics are noise; see water.shadows for the options
    cy.caustics_refractive = False
    cy.blur_glossy = cfg["cycles"]["blur_glossy"]
    cy.sample_clamp_indirect = cfg["cycles"]["clamp_indirect"]
    sc.render.use_persistent_data = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = args.device
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == args.device
        cy.device = "GPU"
    except TypeError:
        cy.device = "CPU"


def setup_color(cfg):
    vs = bpy.context.scene.view_settings
    vs.view_transform = cfg["view_transform"]
    vs.look = cfg["look"]
    vs.exposure = cfg["exposure"]


def setup_bloom(cfg):
    """Glow around highlights: the compositor's Glare node (bloom) on the scene-linear render, before
    the view transform, so only what is really bright blooms (sun glints on water, wet highlights)."""
    b = cfg["bloom"]
    if b["share"] <= 0.0:
        return
    sc = bpy.context.scene
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    layers = nt.nodes.new("CompositorNodeRLayers")
    glare = nt.nodes.new("CompositorNodeGlare")
    glare.glare_type = "BLOOM"
    glare.quality = "HIGH"
    glare.mix = 2.0 * b["share"] - 1.0  # -1: the image only, +1: the glare only
    glare.threshold = b["threshold"]
    glare.size = b["size"]
    out = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(layers.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], out.inputs["Image"])


def setup_caustics(water_obj):
    """Shadow caustics (Cycles MNEE): the sun is refracted by the water surface onto every other mesh."""
    for ob in bpy.context.scene.objects:
        if ob is water_obj:
            ob.cycles.is_caustics_caster = True
        elif ob.type == "MESH":
            ob.cycles.is_caustics_receiver = True
        elif ob.type == "LIGHT":
            ob.data.cycles.is_caustics_light = True


def hdri_sun(image, clamp):
    """Irradiance, colour and direction of the pixels brighter than `clamp` (the sun) in an
    equirectangular HDRI, in the image's own frame (Blender's environment mapping)."""
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    rgb = px.reshape(h, w, 4)[..., :3]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    rows, cols = np.nonzero(lum > clamp)
    elev = ((rows + 0.5) / h - 0.5) * math.pi
    phi = ((cols + 0.5) / w - 0.5) * 2.0 * math.pi
    solid = (2.0 * math.pi / w) * (math.pi / h) * np.cos(elev)
    excess = (rgb[rows, cols] - np.minimum(rgb[rows, cols], clamp)) * solid[:, None]  # energy removed by the clamp
    irradiance = excess.sum(0)
    # Cycles' equirectangular mapping: u = 0.5 - atan2(y, x) / 2pi, i.e. azimuth = -phi
    d = np.stack([np.cos(elev) * np.cos(phi), -np.cos(elev) * np.sin(phi), np.sin(elev)], 1)
    d = (d * excess.sum(1, keepdims=True)).sum(0)
    return irradiance, Vector(d).normalized()


def setup_world(cfg):
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = cfg["hdri_strength"]
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(ASSETS / "hdri" / cfg["hdri"]))
    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(cfg["hdri_rotation"]))
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    color = env.outputs["Color"]
    s = cfg["sun"]
    if s and "from_hdri" in s:
        # Replace the HDRI's tiny, extremely bright sun disc by an analytic sun lamp of the same
        # irradiance: Cycles samples lamps directly, so this removes most of the noise.
        clamp = s["from_hdri"]
        irradiance, d = hdri_sun(env.image, clamp)
        rot = Matrix.Rotation(-math.radians(cfg["hdri_rotation"]), 3, "Z")
        to_sun = rot @ d
        if s.keys() & {"elevation", "azimuth", "azimuth_offset"}:  # move the sun, keep its light (e.g. into
            el = math.radians(s["elevation"]) if "elevation" in s else math.asin(to_sun.z)  # a tub that a low sun
            az = math.radians(s["azimuth"]) if "azimuth" in s else math.atan2(to_sun.y, to_sun.x)  # leaves in shade)
            az += math.radians(s.get("azimuth_offset", 0.0))
            to_sun = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        clip = nt.nodes.new("ShaderNodeVectorMath")
        clip.operation = "MINIMUM"
        clip.inputs[1].default_value = (clamp, clamp, clamp)
        nt.links.new(color, clip.inputs[0])
        color = clip.outputs["Vector"]
        peak = float(irradiance.max())
        s = {"strength": peak * cfg["hdri_strength"] * s.get("scale", 1.0), "angle": s.get("angle", 0.6),
             "color": tuple(float(c) / peak for c in irradiance), "direction": tuple(to_sun)}
        print(f"[render] sun from HDRI: irradiance {np.round(irradiance, 2)}, direction {np.round(tuple(to_sun), 3)}")
    nt.links.new(color, bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    world.cycles.sample_map_resolution = 2048
    if s:
        data = bpy.data.lights.new("Sun", "SUN")
        data.energy = s["strength"]
        data.angle = math.radians(s["angle"])
        data.color = s["color"]
        sun = link(bpy.data.objects.new("Sun", data))
        if "direction" in s:
            to_sun = Vector(s["direction"])
        else:
            el, az = math.radians(s["elevation"]), math.radians(s["azimuth"])
            to_sun = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        sun.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
