"""Build the dart used by scenes/balloon.py: a multi-material glTF made of simple solids.

    python scripts/make_dart.py        # -> assets/models/dart/dart.glb

Steel tip, tungsten barrel, black shaft and four red flights; 13 cm long, tip along +x, modelled
z-up and written y-up as glTF expects. Our own geometry, so it is generated instead of downloaded.
"""

from pathlib import Path

import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/models/dart/dart.glb"
LENGTH = 0.13

MATERIALS = {  # base colour (sRGB 0-255), metallic, roughness
    "steel": ([205, 205, 210], 1.0, 0.18),
    "tungsten": ([95, 95, 100], 1.0, 0.32),
    "shaft": ([12, 12, 14], 0.0, 0.35),
    "flight": ([200, 18, 12], 0.0, 0.45),
}


def along_x(mesh, x0, x1):
    """Lay a trimesh primitive (built along z, centred) on the x axis between x0 and x1."""
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    lo, hi = mesh.bounds[:, 0]
    mesh.apply_scale([(x1 - x0) / (hi - lo), 1.0, 1.0])
    mesh.apply_translation([x0 - mesh.bounds[0, 0], 0.0, 0.0])
    return mesh


def cylinder(r, x0, x1):
    return along_x(trimesh.creation.cylinder(radius=r, height=1.0, sections=32), x0, x1)


def cone(r, x0, x1):
    return along_x(trimesh.creation.cone(radius=r, height=1.0, sections=32), x0, x1)


def flight(angle):
    """A thin kite-shaped fin in the plane spanned by x and the radial direction at `angle`."""
    outline = np.array([[0.0, 0.002], [0.0, 0.013], [0.012, 0.017], [0.036, 0.0045], [0.036, 0.002]])
    t = 0.0004
    top = np.c_[outline, np.full(len(outline), t / 2)]
    bot = np.c_[outline, np.full(len(outline), -t / 2)]
    v = np.vstack([top, bot])
    n = len(outline)
    faces = [[0, k, k + 1] for k in range(1, n - 1)] + [[n, n + k + 1, n + k] for k in range(1, n - 1)]
    for k in range(n):  # side walls
        a, b = k, (k + 1) % n
        faces += [[a, b + n, b], [a, a + n, b + n]]
    mesh = trimesh.Trimesh(v, faces, process=True)
    mesh.fix_normals()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(angle, [1, 0, 0]))
    return mesh


def build():
    parts = {
        "flight": trimesh.util.concatenate([flight(a) for a in np.radians([0, 90, 180, 270])]),
        "shaft": cylinder(0.0021, 0.018, 0.056),
        "tungsten": trimesh.util.concatenate(  # barrel with a few grip rings
            [cylinder(0.0036, 0.056, 0.100)] + [cylinder(0.0039, x, x + 0.003) for x in np.arange(0.064, 0.094, 0.006)]),
        "steel": trimesh.util.concatenate([cylinder(0.0012, 0.100, 0.122), cone(0.0012, 0.122, LENGTH)]),
    }
    z_up_to_y_up = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)  # (x, y, z) -> (x, z, -y)
    scene = trimesh.Scene()
    for name, mesh in parts.items():
        color, metallic, rough = MATERIALS[name]
        mesh.apply_transform(z_up_to_y_up)
        mesh.visual = trimesh.visual.TextureVisuals(
            material=PBRMaterial(name=name, baseColorFactor=color + [255], metallicFactor=metallic, roughnessFactor=rough))
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    scene.export(OUT)
    print(f"-> {OUT}")


if __name__ == "__main__":
    build()
