"""Render settings: defaults, the scene's own settings (Scene.render in scenes/*.py) and command-line looks.

Layers, later ones win:  DEFAULTS  <-  scene.json "render"  <-  --look a.json b.json  <-  --set a.b=v
A shot (--shot name) adds its own "look" right above the scene's settings.

Every key must exist in DEFAULTS (or in OPTIONAL for settings that are None by default), so a
misspelt setting in a scene or a look file stops the render instead of silently changing nothing.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

from acgsim.config import deep_merge, parse_assignment, set_path

DEFAULTS = {
    "hdri": "studio_small_03_2k.hdr", "hdri_strength": 1.0, "hdri_rotation": 0.0,
    "sun": None,                      # {"elevation", "azimuth", "strength", "angle", "color"} or
                                      # {"from_hdri": clamp} -> sun lamp extracted from the HDRI; an extra
                                      # "elevation" / "azimuth" there moves it (same light and colour),
                                      # "azimuth_offset" turns it from where the HDRI has it (degrees)
    "exposure": 0.0,
    "view_transform": "AgX",          # or "Khronos PBR Neutral" (keeps base colours), "Filmic", "Standard";
    "look": "AgX - Medium High Contrast",  # looks belong to a view transform ("None" for the others)
    "floor": None,                    # {"texture", "scale", "size", "z"}
    "camera": {"location": (2.0, -2.0, 1.2), "target": (0.0, 0.0, 0.3), "lens": 40.0, "fstop": 0.0},
    "camera_keys": None,              # [{"frame", "location", "target", "lens"}], smoothly interpolated
    "view": "render",                 # "render", or "particles": the simulation as particles (for comparison)
    "shots": [],                      # [{"name", "frames", "camera", "focus", "look", "transition"}] the
                                      # scene's clip, in order: frames (sim frames, e.g. "96:200:1"),
                                      # camera (render/camera_track.py: static, keys or track), focus
                                      # ("subject": on a tracked subject), look (settings layered over
                                      # the scene's for this shot), transition into it ("cut" or
                                      # seconds of crossfade)
    "preview_camera": None,           # {"pos", "look"}: GGUI snapshots and the live viewer, not Cycles
    "cloth": {"style": "fabric",      # "fabric" (texture below) or "latex" (plain glossy rubber in "color")
              "texture": "fabric_pattern_07", "tint": None, "uv_scale": 3.0, "sheen": 0.5,
              "roughness": None, "thickness": 0.003, "wet_darken": 0.0, "translucency": 0.0,
              "stripes": None, "stripe_repeats": 3.0, "weave_gain": 1.4, "color": (0.8, 0.05, 0.03),
              "stretched_color": None},  # latex: colour when stretched 4x; "color" is then the relaxed
                                      # rubber's, and colour and translucency follow the local stretch
                                      # (acgblend/materials.py latex_material); the shell is "thickness"
                                      # thick throughout (acgblend/dynamic.py ClothView)
    "cloth_looks": [],                # [{"cloth" settings}, ...]: per cloth, in the scene's order, what
                                      # differs from "cloth" (a scene of several sheets: another fabric,
                                      # a tint, no stripes); cloths past the end of the list use "cloth"
    "posts": [],                      # [[x, y, top_z], ...] wooden posts holding pinned corners
    "rigging": None,                  # {"offset", "rope", "ring"}: posts moved out by offset (m), the
                                      # corners hanging from them by ropes (radius) and steel rings
    "strings": [],                    # [{"bottom", "top", "radius", "knot"}] twine a cloth hangs from;
                                      # "knot" > 0 adds a lump of the cloth's material at the bottom
    "post_texture": "wood_planks_grey",
    "glass_tank": False,              # render the collider named "tank" as a glass aquarium
    "water": {"absorption": (0.8, 0.95, 1.0), "density": 2.0,
              "shadows": "clear"},    # "clear": shadow rays cross the surface and the volume absorbs with
                                      # depth; "tinted": one absorption tint per crossing (old look);
                                      # "caustics": the sun refracted by the surface (Cycles MNEE)
    "props": [],                      # [{"path": glTF relative to repo, "matrix": 4x4, "keys": [{"time",
                                      #   "matrix"}] (a moving prop), "remove": [lo, hi] (a box in model
                                      #   coordinates: the asset's loose parts reaching into it are deleted)}]
    "material_overrides": [],         # [{"match": material name prefix, "hue_shift": degrees,
                                      #   "saturation", "value", "roughness", "coat", "coat_roughness"}]
                                      # adjustments of imported glTF materials (a rubber duck's colour)
    "motion_blur": {"enabled": False,  # water, cloth and whitewater by their velocities, bodies and camera
                    "shutter": 0.5},  # by keyframes; open for this share of the time between video frames
    "cycles": {"adaptive_threshold": 0.005, "clamp_indirect": 8.0, "blur_glossy": 0.5,
               "animated_seed": True},  # a new noise pattern every frame (a fixed one sticks to the screen)
    "bloom": {"share": 0.0,           # glow around highlights (compositor Glare, on the scene-linear image):
              "threshold": 30.0,      # share of glare in the result (0: off), brightness it starts at
              "size": 7},             # (in the garden's sun a white surface is ~14, glints of the sun on
                                      # water or wet surfaces 100-10000: only glints glow), its reach (6-9)
    "grade": {"warmth": 0.0,          # applied when the frames are encoded (scripts/make_video.py), so it
              "vignette": 0.0,        # can change without rendering again: red up and blue down by this
              "grain": 0.0},          # share, darker corners (radians, ~0.3 subtle), film grain (~3)
    "surface": {"dir": "mesh",        # water surface: <sim>/<dir>/fluid_NNNNN.ply, made by render/reconstruct.py
                "voxel": 0.7, "kernel": 2.5, "iso": 0.3, "smooth": 8, "kr": 4.0, "centre_smoothing": 0.9,
                "stats_radius": 2.0, "ghosts": [], "calm_blur": 0.0, "calm_speeds": (0.05, 0.25),
                "droplets": 0},       # (parameters as its command-line options)
    "whitewater": {"enabled": False, "dir": "whitewater",  # <sim>/<dir>/NNNNN.npz (render/whitewater.py)
                   "params": {},      # simulation parameters (render/whitewater.py DEFAULTS)
                   "size_scale": 1.0,  # radius of the drawn spheres relative to the simulated size
                   "foam_color": (0.9, 0.92, 0.95)},
    "droplets": True,                 # draw the droplets that reconstruction took out of the surface
    "wet": {"enabled": False, "dir": "wet",  # <sim>/<dir>/maps.npz (render/wetmaps.py)
            "dry_time": 120.0,        # s, wood dries slowly
            "darken": 0.45, "roughness": 0.2,  # wet wood: darker, smoother
            "coat": 0.6,              # film of water on wet surfaces (clear coat, IOR 1.333)
            "tub_material": "wooden_bucket",  # materials of the tub prop (name prefix)
            "body_coat": 0.5},        # wet sheen of the rigid bodies (rubber ducks do not darken)
}

OPTIONAL = {  # settings that are None by default, and the keys they accept when given
    "sun": {"from_hdri", "scale", "angle", "elevation", "azimuth", "azimuth_offset", "strength", "color"},
    "floor": {"texture", "scale", "size", "z"},
    "rigging": {"offset", "rope", "ring"},
}
LIST_ITEMS = {  # keys the dicts of list settings accept
    "material_overrides": {"match", "hue_shift", "saturation", "value", "roughness", "coat", "coat_roughness"},
    "shots": {"name", "frames", "camera", "focus", "look", "transition"},
    "props": {"path", "matrix", "keys", "remove"},
    "cloth_looks": set(DEFAULTS["cloth"]),
}
WATER_SHADOWS = ("clear", "tinted", "caustics")


def _layer(cfg: dict, override: dict) -> dict:
    """deep_merge, except that the OPTIONAL dicts may gain keys (checked against OPTIONAL afterwards)."""
    out = deep_merge(cfg, {k: v for k, v in override.items() if k not in OPTIONAL}, schema=DEFAULTS)
    for key in OPTIONAL.keys() & override.keys():
        value = override[key]
        if isinstance(value, dict) and isinstance(out[key], dict):
            out[key] = deep_merge(out[key], value, strict=False)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _assign(cfg: dict, dotted: str, value) -> None:
    key, _, rest = dotted.partition(".")
    parent, _, last = dotted.rpartition(".")
    if key in OPTIONAL and rest:
        if cfg[key] is None:
            cfg[key] = {}
        cfg[key][rest] = value
    elif parent and _default(parent) == {}:  # an open mapping, e.g. whitewater.params.k_ta=800
        node = cfg
        for k in parent.split("."):
            node = node[k]
        node[last] = value
    else:
        set_path(cfg, dotted, value)


def _default(dotted: str):
    """The default of a dotted setting (None if there is none)."""
    node = DEFAULTS
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def resolve(scene_render: dict, looks=(), assignments=(), shot: str = None) -> dict:
    """Effective settings of a render (see the module docstring); with `shot`, that shot's own look
    is layered over the scene's settings, below the command line's looks and settings (which may
    also define the shots)."""
    if shot is not None:
        own = find_shot(resolve(scene_render, looks, assignments), shot).get("look", {})
        return resolve(_layer(_layer(DEFAULTS, scene_render), own), looks, assignments)
    cfg = _layer(DEFAULTS, scene_render)
    for path in looks:
        cfg = _layer(cfg, json.loads(Path(path).read_text()))
    for text in assignments:
        _assign(cfg, *parse_assignment(text))
    for key, allowed in OPTIONAL.items():
        if cfg[key] is not None:
            unknown = set(cfg[key]) - allowed
            if unknown:
                raise KeyError(f"unknown setting(s) {sorted(unknown)} in '{key}'")
    for key, allowed in LIST_ITEMS.items():
        for item in cfg[key]:
            unknown = set(item) - allowed
            if unknown:
                raise KeyError(f"unknown setting(s) {sorted(unknown)} in an entry of '{key}'")
    if cfg["water"]["shadows"] not in WATER_SHADOWS:
        raise ValueError(f"water.shadows must be one of {WATER_SHADOWS}")
    if cfg["view"] not in ("render", "particles"):
        raise ValueError("view must be 'render' or 'particles'")
    return cfg


NOT_IN_FRAMES = ("grade", "preview_camera", "shots")  # encoding, the live viewer, the edit


def frame_settings(cfg: dict, shot: str = None) -> dict:
    """The settings the rendered frames depend on (for their stamp): not the grade (applied when the
    frames are encoded) or the live viewer's camera, and of the shot list only the camera of the shot
    being rendered."""
    own = find_shot(cfg, shot) if shot else {}
    return {**{k: v for k, v in cfg.items() if k not in NOT_IN_FRAMES},
            "shot": {"camera": own.get("camera"), "focus": own.get("focus")}}


def cloth_settings(cfg: dict, index: int) -> dict:
    """The "cloth" settings of the scene's cloth number `index`: its entry of "cloth_looks" over "cloth"."""
    looks = cfg["cloth_looks"]
    return deep_merge(cfg["cloth"], looks[index]) if index < len(looks) else cfg["cloth"]


def find_shot(cfg: dict, name: str) -> dict:
    for shot in cfg["shots"]:
        if shot["name"] == name:
            return shot
    raise KeyError(f"no shot named '{name}' (the scene has {[s['name'] for s in cfg['shots']]})")


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="render.py")
    ap.add_argument("--sim", required=True)
    ap.add_argument("--frames", default="0:1:1", help="start:stop:step[,start:stop:step...] (python ranges)")
    ap.add_argument("--timeline", default=None, help="the whole video's frames (default: --frames); with motion "
                    "blur, the shutter of a frame is a share of the time to the next video frame")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--res", type=int, nargs=2, default=(1920, 1080))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="METAL")
    ap.add_argument("--mesh-dir", default=None,
                    help="water surfaces in <sim>/<mesh-dir> (default: the surface.dir setting)")
    ap.add_argument("--look", nargs="*", default=[], help="JSON files layered over the scene's render settings")
    ap.add_argument("--set", nargs="*", default=[], dest="assignments", help="single settings, e.g. water.density=1.5")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--force", action="store_true", help="render into a directory made with other settings")
    ap.add_argument("--save-blend", action="store_true")
    ap.add_argument("--dump-scene", default=None, help="build the first frame, write a JSON summary, do not render")
    ap.add_argument("--shot", default=None, help="render a shot of the scene: its look, and its camera path "
                    "from <sim>/camera/<shot>.json (render/camera_track.py); --frames picks from its frames")
    return ap.parse_args(argv)
