"""Render settings: defaults, the scene's own settings (Scene.render in scenes/*.py) and command-line looks.

Layers, later ones win:  DEFAULTS  <-  scene.json "render"  <-  --look a.json b.json  <-  --set a.b=v

Every key must exist in DEFAULTS (or in OPTIONAL for settings that are None by default), so a
misspelt setting in a scene or a look file stops the render instead of silently changing nothing.
"""

import argparse
import json
import sys
from pathlib import Path

from acgsim.config import deep_merge, parse_assignment, set_path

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
    "preview_camera": None,           # {"pos", "look"}: GGUI snapshots and the live viewer, not Cycles
    "cloth": {"style": "fabric",      # "fabric" (texture below) or "latex" (plain glossy rubber in "color")
              "texture": "fabric_pattern_07", "tint": None, "uv_scale": 3.0, "sheen": 0.5,
              "roughness": None, "thickness": 0.003, "wet_darken": 0.0, "translucency": 0.0,
              "stripes": None, "stripe_repeats": 3.0, "weave_gain": 1.4, "color": (0.8, 0.05, 0.03)},
    "posts": [],                      # [[x, y, top_z], ...] wooden posts holding pinned corners
    "strings": [],                    # [{"bottom", "top", "radius", "knot"}] twine a cloth hangs from;
                                      # "knot" > 0 adds a lump of the cloth's material at the bottom
    "post_texture": "wood_planks_grey",
    "glass_tank": False,              # render the collider named "tank" as a glass aquarium
    "water": {"absorption": (0.8, 0.95, 1.0), "density": 2.0},
    "props": [],                      # [{"path": glTF relative to repo, "matrix": 4x4}]
}

OPTIONAL = {  # settings that are None by default, and the keys they accept when given
    "sun": {"from_hdri", "scale", "angle", "elevation", "azimuth", "strength", "color"},
    "floor": {"texture", "scale", "size", "z"},
}


def resolve(scene_render: dict, looks=(), assignments=()) -> dict:
    """Effective settings of a render (see the module docstring)."""
    cfg = deep_merge(DEFAULTS, scene_render)
    for path in looks:
        cfg = deep_merge(cfg, json.loads(Path(path).read_text()))
    for text in assignments:
        set_path(cfg, *parse_assignment(text))
    for key, allowed in OPTIONAL.items():
        if cfg[key] is not None:
            unknown = set(cfg[key]) - allowed
            if unknown:
                raise KeyError(f"unknown setting(s) {sorted(unknown)} in '{key}'")
    return cfg


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="render.py")
    ap.add_argument("--sim", required=True)
    ap.add_argument("--frames", default="0:1:1", help="start:stop:step[,start:stop:step...] (python ranges)")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--res", type=int, nargs=2, default=(1920, 1080))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="METAL")
    ap.add_argument("--mesh-dir", default="mesh", help="water surfaces in <sim>/<mesh-dir> (render/reconstruct.py --out)")
    ap.add_argument("--look", nargs="*", default=[], help="JSON files layered over the scene's render settings")
    ap.add_argument("--set", nargs="*", default=[], dest="assignments", help="single settings, e.g. water.density=1.5")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--force", action="store_true", help="render into a directory made with other settings")
    ap.add_argument("--save-blend", action="store_true")
    ap.add_argument("--dump-scene", default=None, help="build the first frame, write a JSON summary, do not render")
    return ap.parse_args(argv)
