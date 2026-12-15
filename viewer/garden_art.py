"""Geometry for the interactive garden. All units are metres, with +Z up."""

from pathlib import Path

import numpy as np
import trimesh

from viewer.garden import PERCHES

ROOT = Path(__file__).resolve().parents[1]


def rgb(color):
    return np.array(list(bytes.fromhex(color)), dtype=float) / 255.0


def textured_model(path, transform=None):
    mesh = trimesh.load(path, force="mesh", process=True)
    xyz = mesh.vertices[:, [0, 2, 1]] * (1, -1, 1)
    if transform is not None:
        xyz = xyz @ transform[:3, :3].T + transform[:3, 3]
    normals = mesh.vertex_normals[:, [0, 2, 1]] * (1, -1, 1)
    uv = mesh.visual.uv * (1.0, -1.0) + (0.0, 1.0)
    vertices = np.column_stack((xyz, normals, np.ones_like(xyz), uv))
    return vertices.astype("f4"), mesh.faces.astype("i4"), mesh.visual.material.baseColorTexture


class Scenery:
    """Batch the static geometry into one mesh. Keep separate normals on hard edges."""

    def __init__(self):
        self.parts = []
        self.rng = np.random.default_rng(52)

    def triangles(self, mesh, color, smooth=False):
        xyz = mesh.triangles.reshape(-1, 3)
        normals = (
            mesh.vertex_normals[mesh.faces.ravel()] if smooth else np.repeat(mesh.face_normals, 3, axis=0)
        )
        self.parts.append(
            np.column_stack((xyz, normals, np.broadcast_to(rgb(color), xyz.shape), np.zeros((len(xyz), 2))))
        )

    def box(self, p, size, color):
        self.triangles(trimesh.creation.box(extents=size).apply_translation(p), color)

    def rod(self, a, b, r, color, n=14):
        self.triangles(trimesh.creation.cylinder(r, segment=[a, b], sections=n), color)

    def ball(self, p, scale, color, detail=1):
        obj = trimesh.creation.icosphere(subdivisions=detail).apply_scale(scale).apply_translation(p)
        self.triangles(obj, color, True)

    def leaves(self, p, scale, count=15):
        greens = ["186351", "478f56", "78b85a", "2d805c", "4a9e67", "97c956"]
        for i in range(count):
            th = i * 2.39996
            out = np.array([np.cos(th), np.sin(th), 0.0])
            side = np.array([-out[1], out[0], 0.0])
            spread = self.rng.uniform(0.12, 0.42)
            height = self.rng.uniform(0.30, 0.58) - 0.52 * spread
            v = [p]
            for t in [0.32, 0.66, 0.90]:
                c = p + scale * (out * spread * t + np.array([0, 0, height * np.sin(t * 1.9)]))
                width = scale * 0.063 * np.sin(t * 3.14)
                v += [c - side * width, c + np.array([0, 0, width * 0.56]), c + side * width]
            v.append(p + scale * (out * spread + np.array([0, 0, height * 0.8])))
            f = [[0, 1, 2], [0, 2, 3], [7, 10, 8], [8, 10, 9]]
            for a in (1, 2, 4, 5):
                f.extend([[a, a + 3, a + 1], [a + 1, a + 3, a + 4]])
            self.triangles(trimesh.Trimesh(v, f, process=False), self.rng.choice(greens))

    def pot(self, x, y, size, color, flowers=False):
        def pos(z):
            return np.array([x, y, size * z])

        pot = trimesh.creation.cylinder(0.17, height=0.29, sections=20)
        pot.vertices[pot.vertices[:, 2] < 0, :2] *= 0.72
        self.triangles(pot.apply_scale(size).apply_translation(pos(0.145)), color)
        self.rod(pos(0.26), pos(0.30), 0.18 * size, color, 28)
        self.rod(pos(0.30), pos(0.304), 0.155 * size, "563f2c", 28)
        self.leaves(pos(0.30), size)
        if flowers:
            for i in range(7):
                mid = pos(0.7 + 0.12 * np.sin(i * 2.3)) + size * np.array(
                    [0.13 * np.cos(i * 2.4), 0.13 * np.sin(i * 2.4), 0]
                )
                self.rod(pos(0.3), mid, 0.005 * size, "568849", 6)
                for j in range(7):
                    angle = j * 2 * np.pi / 7
                    petal = np.array([np.sin(angle), 0.47 * np.cos(angle), 0.86 * np.cos(angle)])
                    self.ball(mid + petal * 0.036 * size, [0.024 * size] * 3, "fff3ce", 0)
                self.ball(mid + np.array([0, -0.007, 0.004]), 0.023 * size, "ffa222", 1)

    def garden(self):
        # The four posts are outside the loaded area. Small ropes join them to the corner pins.
        for x in (-0.59, 0.59):
            for y in (-0.59, 0.59):
                self.box((x, y, 0.445), (0.061, 0.061, 0.89), "bd7743")
                self.box((x, y, 0.04), (0.074, 0.074, 0.08), "445d57")
                self.box((x, y, 0.89), (0.069, 0.069, 0.015), "ebb773")
                self.box((x, y, 0.902), (0.045, 0.045, 0.009), "86512a")
                for z in (0.844, 0.854, 0.864):
                    self.rod([x, y, z], [x, y, z + 0.009], 0.044, "f6e4b6")
        for x, y, z in PERCHES:
            self.rod([x, y, 0], [x, y, z - 0.018], 0.087, "b37140", 24)
            self.rod([x, y, z - 0.024], [x, y, z - 0.006], 0.089, "226e68", 24)
            self.rod([x, y, z - 0.006], [x, y, z], 0.088, "efc78c", 24)
        for x, y, s, col, flower in [
            (-1.30, 0.7, 1.12, "cf6132", True),
            (1.15, 0.44, 0.9, "df793c", True),
            (1.45, 0.78, 1.3, "3b968e", False),
            (-1.68, 0.33, 0.84, "389382", False),
            (1.77, -0.41, 0.72, "b16440", False),
            (-0.88, 1.23, 0.84, "e6b16e", False),
        ]:
            self.pot(x, y, s, col, flower)
        # Landscape outside the deck.
        for i in range(24):
            a = 2.0 * np.pi * i / 24
            x, y = 3.1 * np.cos(a), 3.1 * np.sin(a)
            first = len(self.parts)
            for dx, dy, s in [(0.0, 0.0, 1.0), (0.36, 0.2, 0.85)]:
                h = self.rng.uniform(0.18, 0.72)
                self.ball(
                    (x + dx, y + dy, h * 0.4),
                    [0.62 * s, 0.61 * s, 0.57 * s + h * 0.27],
                    self.rng.choice(["77ae61", "60a966", "9dc968", "38825f", "46935c"]),
                )
            if i % 3:
                self.rod((x, y, -0.1), (x, y, 1.8), 0.067, "755039")
                self.ball(
                    (x, y, 1.78), [0.91, 0.89, 1.11], self.rng.choice(["3b9360", "498365", "6ba456"]), 2
                )
                self.ball((x - 0.39, y + 0.14, 1.48), [0.68, 0.52, 0.69], "89bb57")
            # Untextured trees carry a common group centre in the UV lanes.
            # Hide the whole cluster when it would stand between the camera and the garden.
            for part in self.parts[first:]:
                part[:, 9:11] = x, y
        return self.data()

    def data(self):
        return np.concatenate(self.parts).astype("f4")
