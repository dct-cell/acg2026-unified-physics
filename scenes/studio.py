"""Shared pieces of the studio scenes (a glass tank on a concrete floor, scenes/looks.py `studio`).

Not a scene itself. The water is the hero scenes' (scenes/balloon.py WATER); the tank's glass and
floor add the density missing behind them (fluid_wall_density, physics/fluid.py), so the water meets
the glass without a gap, and do not pull it (no adhesion).
"""

from pathlib import Path

import numpy as np

from acgsim.scene import TANK, Collider
from scenes.balloon import WATER

ROOT = Path(__file__).resolve().parents[1]
DUCK = ROOT / "assets/models/rubber_duck_toy/rubber_duck_toy.gltf"

STUDIO_WATER = {**WATER, "fluid_wall_density": True}

# Render materials of the bodies without a model (acgsim.scene.RigidBody.material)
MATERIALS = {
    "foam": {"color": (0.9, 0.9, 0.86), "roughness": 0.85},
    "pine": {"color": (0.78, 0.58, 0.36), "roughness": 0.55},
    "ice": {"color": (0.88, 0.96, 1.0), "roughness": 0.04, "inputs": {"Transmission Weight": 1.0, "IOR": 1.31}},
    "plastic": {"color": (0.72, 0.05, 0.04), "roughness": 0.22, "inputs": {"Coat Weight": 0.6}},
    "brick": {"color": (0.48, 0.19, 0.11), "roughness": 0.9},
    "steel": {"color": (0.62, 0.62, 0.64), "roughness": 0.3, "metallic": 1.0},
    "granite": {"color": (0.36, 0.36, 0.38), "roughness": 0.65},
}


def tank(half, friction=0.3):
    """The glass tank (rendered by name): inside half extents `half`, standing on the floor. Its walls
    reach up without end in the simulation, so nothing outside its footprint can be simulated."""
    hx, hy, hz = half
    return Collider(TANK, a=(0.0, 0.0, hz), b=(hx, hy, hz), name="tank", friction=friction)


def substeps(radius, speed=4.0, fps=60):
    """Substeps per frame for which water at `speed` (m/s) moves less than one particle radius each."""
    return max(8, int(np.ceil(speed / (fps * radius))))
