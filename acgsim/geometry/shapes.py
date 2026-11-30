"""Mesh generation, asset loading and particle sampling (host side, NumPy + one Taichi kernel)."""

from pathlib import Path

import numpy as np
import taichi as ti

from ..scene import RigidBody


# ---------------------------------------------------------------------------- meshes
def grid_cloth(size_u: float, size_v: float, nu: int, nv: int, origin, axis_u, axis_v):
    """Rectangular cloth with (nu+1) x (nv+1) vertices and alternating diagonals.

    Returns vertices, triangles and the indices of the four corners (u0v0, u1v0, u0v1, u1v1).
    """
    origin = np.asarray(origin, float)
    au = np.asarray(axis_u, float) / np.linalg.norm(axis_u)
    av = np.asarray(axis_v, float) / np.linalg.norm(axis_v)
    i, j = np.meshgrid(np.arange(nu + 1), np.arange(nv + 1), indexing="ij")
    verts = origin + (i[..., None] * (size_u / nu)) * au + (j[..., None] * (size_v / nv)) * av
    verts = verts.reshape(-1, 3)

    def vid(a, b):
        return a * (nv + 1) + b

    tris = []
    for a in range(nu):
        for b in range(nv):
            v00, v10, v01, v11 = vid(a, b), vid(a + 1, b), vid(a, b + 1), vid(a + 1, b + 1)
            if (a + b) % 2 == 0:
                tris += [(v00, v10, v11), (v00, v11, v01)]
            else:
                tris += [(v00, v10, v01), (v10, v11, v01)]
    corners = np.array([vid(0, 0), vid(nu, 0), vid(0, nv), vid(nu, nv)])
    return verts, np.asarray(tris, np.int64), corners


def icosphere(radius: float, subdivisions: int, center=(0.0, 0.0, 0.0)):
    t = (1.0 + 5 ** 0.5) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
             (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.asarray(v, float) / np.linalg.norm(v) for v in verts]
    for _ in range(subdivisions):
        cache = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    v = np.asarray(verts) * radius + np.asarray(center, float)
    return v, np.asarray(faces, np.int64)


def box_mesh(half_extents):
    hx, hy, hz = half_extents
    v = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int64)
    return v, f


def rotation_matrix(axis, angle_deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    th = np.deg2rad(angle_deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def load_asset(path):
    """Vertices (z-up) and triangles of a glTF/OBJ asset.

    glTF is y-up; like Blender's importer we map (x, y, z) -> (x, -z, y), a proper rotation, so the
    triangle winding is unchanged.
    """
    import trimesh

    m = trimesh.load(path, force="mesh", process=True)
    v = np.asarray(m.vertices, float)
    if str(path).lower().endswith((".gltf", ".glb")):
        v = v[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    return v, np.asarray(m.faces, np.int64)


# ---------------------------------------------------------------------------- sampling
@ti.kernel
def _winding_numbers(pts: ti.types.ndarray(), tri: ti.types.ndarray(), out: ti.types.ndarray()):
    """Generalized winding number (Jacobson et al. 2013): sum of signed triangle solid angles / 4pi.

    Robust for meshes with holes or self-intersections, which most downloaded assets have.
    """
    for i in range(pts.shape[0]):
        p = ti.Vector([pts[i, 0], pts[i, 1], pts[i, 2]])
        total = 0.0
        for t in range(tri.shape[0]):
            a = ti.Vector([tri[t, 0, 0], tri[t, 0, 1], tri[t, 0, 2]]) - p
            b = ti.Vector([tri[t, 1, 0], tri[t, 1, 1], tri[t, 1, 2]]) - p
            c = ti.Vector([tri[t, 2, 0], tri[t, 2, 1], tri[t, 2, 2]]) - p
            la, lb, lc = a.norm(), b.norm(), c.norm()
            num = a.dot(b.cross(c))
            den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb
            total += 2.0 * ti.atan2(num, den)
        out[i] = total / (4.0 * 3.141592653589793)


def voxelize(vertices, triangles, spacing: float) -> np.ndarray:
    """Lattice points (spacing apart) inside a triangle mesh."""
    v = np.asarray(vertices, np.float64)
    tri = np.ascontiguousarray(v[np.asarray(triangles)], np.float32)
    lo, hi = v.min(0), v.max(0)
    axes = [np.arange(lo[k] + 0.5 * spacing, hi[k], spacing) for k in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    wn = np.zeros(len(pts), np.float32)
    _winding_numbers(np.ascontiguousarray(pts), tri, wn)
    return pts[np.abs(wn) > 0.5].astype(np.float64)  # |wn| is robust to flipped orientation


def _rigid(points, mesh_v, mesh_f, density, position, rotation, velocity, angular_velocity, name,
           particle_density=None):
    """The body frame: particles and render mesh shifted so that the centre of mass is the origin
    (the only place where this centring happens; the solver relies on it)."""
    if particle_density is None:
        center = points.mean(axis=0)
    else:
        center = np.average(points, axis=0, weights=np.asarray(particle_density, float))
    return RigidBody(
        local_points=points - center,
        mesh_vertices=np.asarray(mesh_v, float) - center,
        mesh_triangles=np.asarray(mesh_f, np.int64),
        density=density,
        particle_density=None if particle_density is None else np.asarray(particle_density, float),
        position=tuple(position),
        rotation=np.eye(3) if rotation is None else np.asarray(rotation, float),
        velocity=tuple(velocity),
        angular_velocity=tuple(angular_velocity),
        name=name,
    )


def rigid_from_mesh(vertices, triangles, spacing, density, position, rotation=None,
                    velocity=(0, 0, 0), angular_velocity=(0, 0, 0), name="rigid"):
    pts = voxelize(vertices, triangles, spacing)
    if len(pts) == 0:
        raise ValueError(f"{name}: mesh too small for particle spacing {spacing}")
    return _rigid(pts, vertices, triangles, density, position, rotation, velocity, angular_velocity, name)


def box_rigid(half_extents, spacing, density, position, rotation=None, velocity=(0, 0, 0),
              angular_velocity=(0, 0, 0), name="box"):
    """Box-shaped rigid body sampled on a lattice (no voxelisation needed)."""
    h = np.asarray(half_extents, float)
    counts = np.maximum(1, np.round(2 * h / spacing).astype(int))
    axes = [(np.arange(c) + 0.5) * (2 * h[k] / c) - h[k] for k, c in enumerate(counts)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    v, f = box_mesh(h)
    return _rigid(pts, v, f, density, position, rotation, velocity, angular_velocity, name)


def rigid_from_model(path, size, spacing, density, position, rotation=None, velocity=(0, 0, 0),
                     angular_velocity=(0, 0, 0), name=None, release_time=0.0, root=None):
    """Rigid body from a textured asset; `size` is its largest extent after scaling.

    Blender re-imports the same file for rendering and places it in the body frame with
    `render_model["matrix"]` (model coordinates -> body frame), so textures are preserved.
    """
    v, f = load_asset(path)
    c0 = 0.5 * (v.min(0) + v.max(0))
    s = size / float((v.max(0) - v.min(0)).max())
    body = rigid_from_mesh((v - c0) * s, f, spacing, density, position, rotation, velocity,
                           angular_velocity, name=name or Path(path).stem)
    center = (v[0] - c0) * s - body.mesh_vertices[0]  # centring applied by _rigid
    M = np.eye(4)
    M[:3, :3] *= s
    M[:3, 3] = -s * c0 - center
    body.render_model = _model_ref(path, M, root)
    body.release_time = release_time
    return body


def rigid_from_points(points, path, density, position, rotation=None, velocity=(0, 0, 0),
                      angular_velocity=(0, 0, 0), name=None, release_time=0.0, sharp=False, root=None,
                      particle_density=None):
    """Rigid body from hand-placed particles in the asset's own (z-up) coordinates, rendered with the asset.

    For thin objects (a dart) that a particle-spacing voxelisation would mostly miss. `particle_density`
    (one value per point) gives a body made of several materials its real centre of mass and inertia.
    """
    v, f = load_asset(path)
    body = _rigid(np.asarray(points, float), v, f, density, position, rotation, velocity, angular_velocity,
                  name or Path(path).stem, particle_density)
    M = np.eye(4)
    M[:3, 3] = body.mesh_vertices[0] - v[0]  # the centring applied by _rigid
    body.render_model = _model_ref(path, M, root)
    body.release_time = release_time
    body.sharp = sharp
    return body


def _model_ref(path, matrix, root=None):
    rel = Path(path).resolve()
    if root is not None:
        rel = rel.relative_to(Path(root).resolve())
    return {"path": str(rel), "matrix": np.asarray(matrix).tolist()}
