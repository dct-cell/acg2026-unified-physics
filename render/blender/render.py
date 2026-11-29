"""Headless Blender (4.2 LTS, Cycles) renderer for acgsim exports.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup -P render/blender/render.py -- \
        --sim out/backyard --frames 0:600:2 --samples 128 --res 1920 1080 --out renders/backyard

Reads  <sim>/scene.json   (static data + the scene's "render" settings, see DEFAULTS)
       <sim>/frames/NNNNN.npz            cloth / rigid state per frame
       <sim>/mesh/fluid_NNNNN.ply        water surface (render/reconstruct.py)
Writes <out>/NNNNN.png
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"

# Every key can be overridden by the scene (Scene.render in scenes/*.py).
DEFAULTS = {
    "hdri": "studio_small_03_2k.hdr", "hdri_strength": 1.0, "hdri_rotation": 0.0,
    "sun": None,                      # {"elevation", "azimuth", "strength", "angle", "color"} or
                                      # {"from_hdri": clamp} -> sun lamp extracted from the HDRI; an extra
                                      # "elevation" there raises it (same light, azimuth and colour)
    "exposure": 0.0,
    "look": "AgX - Medium High Contrast",
    "floor": None,                    # {"texture", "scale", "size", "z"}
    "camera": {"location": (2.0, -2.0, 1.2), "target": (0.0, 0.0, 0.3), "lens": 40.0, "fstop": 0.0},
    "camera_keys": None,              # [{"frame", "location", "target", "lens"}], smoothly interpolated
    "cloth": {"style": "fabric",      # "fabric" (texture below) or "latex" (plain glossy rubber in "color")
              "texture": "fabric_pattern_07", "tint": None, "uv_scale": 3.0, "sheen": 0.5,
              "roughness": None, "thickness": 0.003, "wet_darken": 0.0, "translucency": 0.0,
              "stripes": None, "stripe_repeats": 3.0, "color": (0.8, 0.05, 0.03)},
    "posts": [],                      # [[x, y, top_z], ...] wooden posts holding pinned corners
    "strings": [],                    # [{"bottom", "top", "radius", "knot"}] twine a cloth hangs from;
                                      # "knot" > 0 adds a lump of the cloth's material at the bottom
    "post_texture": "wood_planks_grey",
    "glass_tank": False,              # render the collider named "tank" as a glass aquarium
    "water": {"absorption": (0.8, 0.95, 1.0), "density": 2.0},
    "props": [],                      # [{"path": glTF relative to repo, "matrix": 4x4}]
}


# ----------------------------------------------------------------------------- small utils
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--frames", default="0:1:1", help="start:stop:step[,start:stop:step...] (python ranges)")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--res", type=int, nargs=2, default=(1920, 1080))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="METAL")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--save-blend", action="store_true")
    return ap.parse_args(argv)


def settings(meta):
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in meta.get("render", {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def set_geometry(mesh, verts, faces, normals=None):
    mesh.clear_geometry()
    verts = np.ascontiguousarray(verts, np.float32)
    faces = np.ascontiguousarray(faces, np.int32)
    n, m = len(verts), len(faces)
    mesh.vertices.add(n)
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(3 * m)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(m)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * m, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set("use_smooth", np.ones(m, dtype=bool))
    if normals is not None and len(normals) == n:
        mesh.normals_split_custom_set_from_vertices(np.ascontiguousarray(normals, np.float32).reshape(-1, 3))
    mesh.update()


def read_ply(path):
    """Binary PLY written by render/reconstruct.py (float xyz [+ normals], uchar-int faces)."""
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        nv = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
        nf = int(next(h for h in header if h.startswith("element face")).split()[-1])
        n_props = sum(1 for h in header if h.startswith("property float"))
        v = np.frombuffer(fh.read(nv * 4 * n_props), dtype="<f4").reshape(nv, n_props)
        f = np.frombuffer(fh.read(nf * 13), dtype=[("n", "u1"), ("i", "<i4", (3,))])["i"]
    return v[:, :3].copy(), f.copy(), (v[:, 3:6].copy() if n_props >= 6 else None)


def smoothstep(a):
    a = min(max(a, 0.0), 1.0)
    return a * a * (3.0 - 2.0 * a)


# ----------------------------------------------------------------------------- render setup
def setup_cycles(args):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y = args.res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "16"
    cy = sc.cycles
    cy.samples = args.samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.01
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cy.denoising_use_gpu = True
    cy.max_bounces = 24
    cy.diffuse_bounces = 4
    cy.glossy_bounces = 8
    cy.transmission_bounces = 24
    cy.transparent_max_bounces = 16
    cy.caustics_reflective = False   # caustics are faked by tinted shadow rays (see water_material)
    cy.caustics_refractive = False
    cy.blur_glossy = 0.5
    cy.sample_clamp_indirect = 8.0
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
    vs.view_transform = "AgX"
    vs.look = cfg["look"]
    vs.exposure = cfg["exposure"]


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
        if "elevation" in s:  # e.g. light the water inside a tub that a low sun would leave in shadow
            el, az = math.radians(s["elevation"]), math.atan2(to_sun.y, to_sun.x)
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


class CameraRig:
    """Static camera, or a smooth path through key poses (location / target / lens per frame)."""

    def __init__(self, cfg):
        self.keys = cfg["camera_keys"]
        c = cfg["camera"]
        data = bpy.data.cameras.new("Camera")
        data.sensor_width = 36.0
        self.obj = link(bpy.data.objects.new("Camera", data))
        bpy.context.scene.camera = self.obj
        self.fstop = c.get("fstop", 0.0)
        if not self.keys:
            self.keys = [{"frame": 0, "location": c["location"], "target": c["target"], "lens": c["lens"]}]
        if self.fstop > 0:
            data.dof.use_dof = True
            data.dof.aperture_fstop = self.fstop

    def pose(self, frame):
        ks = self.keys
        if frame <= ks[0]["frame"] or len(ks) == 1:
            a, b, t = ks[0], ks[0], 0.0
        elif frame >= ks[-1]["frame"]:
            a, b, t = ks[-1], ks[-1], 0.0
        else:
            j = next(i for i in range(1, len(ks)) if ks[i]["frame"] >= frame)
            a, b = ks[j - 1], ks[j]
            t = smoothstep((frame - a["frame"]) / (b["frame"] - a["frame"]))
        loc = Vector(a["location"]).lerp(Vector(b["location"]), t)
        tgt = Vector(a["target"]).lerp(Vector(b["target"]), t)
        self.obj.location = loc
        self.obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        self.obj.data.lens = a["lens"] + (b["lens"] - a["lens"]) * t
        self.obj.data.dof.focus_distance = (tgt - loc).length


# ----------------------------------------------------------------------------- materials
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


# ----------------------------------------------------------------------------- static set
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


# ----------------------------------------------------------------------------- dynamic objects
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


def rigid_views(meta):
    bodies = []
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
        bodies.append(body)
    return bodies


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    sim = Path(args.sim)
    meta = json.loads((sim / "scene.json").read_text())
    cfg = settings(meta)
    out_dir = Path(args.out or ROOT / "renders" / meta["name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles(args)
    setup_color(cfg)
    setup_world(cfg)
    camera = CameraRig(cfg)
    add_floor(cfg)
    add_posts(cfg)
    add_strings(cfg)
    if cfg["glass_tank"]:
        add_glass_tank(meta)
    for k, prop in enumerate(cfg["props"]):
        import_model(prop["path"], f"Prop{k}").matrix_world = Matrix(prop["matrix"])

    water = link(bpy.data.objects.new("Water", bpy.data.meshes.new("Water")))
    water.data.materials.append(water_material(cfg["water"]))

    frames = sorted((sim / "frames").glob("*.npz"))
    first = np.load(frames[0])
    cloths = [ClothView(ci, np.asarray(cm["triangles"], np.int32), first[f"cloth{ci}_x"], cfg["cloth"])
              for ci, cm in enumerate(meta["cloths"])]
    bodies = rigid_views(meta)

    wanted = sorted({f for seg in args.frames.split(",") for f in range(*(int(v) for v in seg.split(":")))})
    for fi in (f for f in wanted if f < len(frames)):
        target = out_dir / f"{fi:05d}.png"
        if args.skip_existing and target.exists():
            continue
        t0 = time.perf_counter()
        fr = np.load(frames[fi])
        ply = sim / "mesh" / f"fluid_{frames[fi].stem}.ply"
        if ply.exists():
            set_geometry(water.data, *read_ply(ply))
        for cv in cloths:
            cv.update(fr)
        for bi, body in enumerate(bodies):
            m = Matrix(fr["rigid_R"][bi].tolist()).to_4x4()
            m.translation = Vector(fr["rigid_com"][bi].tolist())
            body.matrix_world = m
        camera.pose(fi)
        bpy.context.scene.render.filepath = str(target)
        bpy.ops.render.render(write_still=True)
        print(f"[render] frame {fi} done in {time.perf_counter() - t0:.1f}s", flush=True)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "scene.blend"))


main()
