"""Shared render looks (the Blender settings stored in Scene.render); scenes copy one and tweak it:
the garden (backyard, balloon, sheets), the studio (dam break, buoyancy), the morning floor (the toy
scenes: knockdown, drape) and the dark studio lit from behind (wave).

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
}

_STUDIO = {
    # photo studio, glass aquarium on a concrete floor
    "hdri": "photo_studio_loft_hall_2k.hdr", "hdri_strength": 1.0, "hdri_rotation": 0.0,
    "exposure": 0.0, "look": "AgX - Medium High Contrast",
    "floor": {"texture": "concrete_floor_02", "scale": 1.5, "size": 12.0, "z": -0.009},
    "glass_tank": True,
    "water": {"absorption": (0.7, 0.9, 0.95), "density": 2.5},
}


_MORNING = {
    # a wooden floor indoors in the low sun of an early morning: the loft's soft light for the shadows,
    # and a warm sun lamp from the front left (a sunrise HDRI turned everything red: its sun is at 8
    # degrees, three times as red as blue)
    "hdri": "photo_studio_loft_hall_2k.hdr", "hdri_strength": 0.4, "hdri_rotation": 0.0,
    "sun": {"elevation": 14.0, "azimuth": 205.0, "strength": 7.0, "angle": 1.2, "color": (1.0, 0.80, 0.58)},
    "exposure": 0.1, "look": "AgX - Base Contrast",
    "floor": {"texture": "wood_floor_deck", "scale": 1.0, "size": 14.0},
}

_BACKLIT = {
    # a dark photo studio: its softboxes dimmed to a fill, and one lamp behind the glass tank, to the
    # right, that shines through the water towards the camera (which looks along +y)
    "hdri": "studio_small_03_2k.hdr", "hdri_strength": 0.25, "hdri_rotation": 0.0,
    "sun": {"elevation": 32.0, "azimuth": 60.0, "strength": 5.0, "angle": 4.0, "color": (1.0, 0.97, 0.92)},
    "exposure": 0.2, "look": "AgX - Medium High Contrast",
    "floor": {"texture": "concrete_floor_02", "scale": 1.5, "size": 12.0, "z": -0.009},
    "glass_tank": True,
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


def backlit(**overrides) -> dict:
    return deep_merge(_BACKLIT, overrides, strict=False)


def morning(**overrides) -> dict:
    """The morning floor, with a crate and a plant behind the toys (out of their reach: props are not
    simulated)."""
    dressing = [prop("wooden_crate_01", -1.5, 1.3, 22.0), prop("potted_plant_04", 0.6, 1.7, 0.0)]
    return deep_merge({**_MORNING, "props": dressing}, overrides, strict=False)
