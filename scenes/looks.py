"""Shared render looks (the Blender settings stored in Scene.render); scenes copy one and tweak it.

Every key is documented in render/blender/acgblend/settings.py (DEFAULTS); the renderer rejects
unknown keys.
"""

import numpy as np

from acgsim.config import deep_merge

CREAM, TERRACOTTA, TEAL, MUSTARD = (0.62, 0.55, 0.42), (0.36, 0.06, 0.02), (0.01, 0.12, 0.14), (0.50, 0.28, 0.02)
HAMMOCK_STRIPES = [[0.0, CREAM], [0.12, TERRACOTTA], [0.2, CREAM], [0.28, TEAL], [0.42, CREAM],
                   [0.5, MUSTARD], [0.58, CREAM], [0.66, TEAL], [0.8, CREAM], [0.88, TERRACOTTA]]

_GARDEN = {
    # autumn park at golden hour; the HDRI's sun disc is replaced by an equivalent sun lamp
    "hdri": "sunny_vondelpark_4k.hdr", "hdri_strength": 1.0, "hdri_rotation": 110.0,
    "sun": {"from_hdri": 30.0, "angle": 1.0}, "exposure": 0.2, "look": "AgX - Base Contrast",
    "floor": {"texture": "wood_planks_grey", "scale": 1.0, "size": 16.0},
    "cloth": {"texture": "rough_linen", "uv_scale": 8.0, "sheen": 0.3, "roughness": None, "weave_gain": 1.2,
              "thickness": 0.004, "wet_darken": 0.3, "translucency": 0.2, "stripe_repeats": 1.0,
              "stripes": HAMMOCK_STRIPES},
    "water": {"absorption": (0.75, 0.92, 0.9), "density": 1.2},
    # subtle finishing: sun glints glow a little, and (when encoded) warmer midtones, soft corners, grain
    "bloom": {"share": 0.04, "threshold": 30.0, "size": 7},
    "grade": {"warmth": 0.03, "vignette": 0.3, "grain": 2.5},
}

_STUDIO = {
    # photo studio, glass aquarium on a concrete floor
    "hdri": "photo_studio_loft_hall_2k.hdr", "hdri_strength": 1.0, "hdri_rotation": 0.0,
    "exposure": 0.0, "look": "AgX - Medium High Contrast",
    "floor": {"texture": "concrete_floor_02", "scale": 1.5, "size": 12.0, "z": -0.009},
    "glass_tank": True,
    "water": {"absorption": (0.7, 0.9, 0.95), "density": 2.5},
}


def prop(name: str, x: float, y: float, turn: float = 0.0, lift: float = 0.0) -> dict:
    """A Poly Haven model (scripts/fetch_assets.py) standing on the deck at (x, y), turned about the
    vertical by `turn` degrees and raised by `lift` (for models whose origin is not at their base)."""
    a = np.radians(turn)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[:3, 3] = (x, y, lift)
    return {"path": f"assets/models/{name}/{name}.gltf", "matrix": np.round(m, 6).tolist()}


def garden(**overrides) -> dict:
    return deep_merge(_GARDEN, overrides, strict=False)  # scenes add keys the look does not set


def studio(**overrides) -> dict:
    return deep_merge(_STUDIO, overrides, strict=False)
