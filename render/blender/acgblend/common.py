"""Paths and small Blender helpers used by every module of the package."""

from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "assets"


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def set_geometry(mesh, verts, faces, normals=None):
    """Replace a mesh's geometry by triangles (vertex normals optional), all faces smooth."""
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
