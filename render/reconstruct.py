"""Fluid surface reconstruction with anisotropic kernels (Yu & Turk 2013), on the GPU.

For every fluid particle i:
  1. weighted neighbourhood mean and covariance C_i (weights w = 1 - (d/R)^3, R = neighbourhood radius)
  2. Laplacian smoothing of the kernel centre:  xbar_i = (1-lambda) x_i + lambda * mean_i
  3. SVD C_i = Q diag(s) Q^T, principal radii sigma_k = sqrt(s_k), clamped to sigma_1 / k_r and
     normalised to unit volume (sigma_1 sigma_2 sigma_3 = 1); particles with few neighbours (spray)
     get a smaller isotropic kernel k_n.
     G_i = Q diag(1/sigma) Q^T / h
  4. splat  phi(x) = sum_i V det(G_i) P(|G_i (x - xbar_i)|)  onto a dense voxel grid
     (P = normalised poly6 profile with unit support), so phi ~ 1 inside the bulk.
  5. marching cubes on phi at iso level ~0.5 (scikit-image) -> triangle mesh with normals.

Elongated kernels follow thin sheets and filaments, so splashes come out as smooth sheets instead
of the "bubbly" blobs of isotropic reconstruction.
"""

import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from acgsim.core.grid import NeighborGrid  # noqa: E402

DEFAULT_VOXEL = 0.7    # voxel size in particle radii
DEFAULT_KERNEL = 2.5   # isotropic kernel support in particle spacings
DEFAULT_ISO = 0.3      # volume-preserving (radius error < 1%), see tests/check_reconstruction.py
DEFAULT_SMOOTH = 8     # Taubin iterations


@ti.data_oriented
class AnisotropicReconstructor:
    def __init__(self, radius: float, capacity: int, domain_min, domain_max, voxel: float,
                 max_voxels: int = 200_000_000, smoothing: float = 0.9, k_r: float = 4.0,
                 k_n: float = 0.5, n_eps: int = 12, kernel_scale: float = 2.0):
        self.r = float(radius)
        self.spacing = 2.0 * self.r
        self.R = 2.0 * self.spacing            # neighbourhood radius for statistics
        self.h = kernel_scale * self.spacing   # isotropic kernel support of the field
        self.voxel = float(voxel)
        self.lam = smoothing
        self.k_r = k_r
        self.k_n = k_n
        self.n_eps = n_eps
        self.capacity = capacity
        self.max_voxels = max_voxels
        # unit-support poly6 normalisation: integral over the unit ball of (1-q^2)^3 = 32 pi / 105
        self.norm = 105.0 / (32.0 * math.pi)
        self.volume = self.spacing ** 3

        self.x = ti.Vector.field(3, ti.f32, shape=capacity)
        self.xbar = ti.Vector.field(3, ti.f32, shape=capacity)
        self.G = ti.Matrix.field(3, 3, ti.f32, shape=capacity)
        self.detG = ti.field(ti.f32, shape=capacity)
        self.extent = ti.field(ti.f32, shape=capacity)
        self.phi = ti.field(ti.f32, shape=max_voxels)
        self.grid = NeighborGrid(capacity, domain_min, domain_max, self.R)
        self.n = 0

    # ------------------------------------------------------------------ public
    def reconstruct(self, pos: np.ndarray, iso: float = 0.3, anisotropic: bool = True):
        """Triangle mesh (vertices, faces, normals) of the fluid surface."""
        n = len(pos)
        empty = (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32))
        if n < 4:
            return empty
        if n > self.capacity:
            raise ValueError("too many particles for this reconstructor")
        pad = np.zeros((self.capacity, 3), np.float32)
        pad[:n] = pos
        self.x.from_numpy(pad)
        self.n = n
        self.grid.build(self.x, n)
        self._anisotropy(n, 1 if anisotropic else 0)

        # Splat + marching cubes per spatial cluster: a few far-flung droplets must not blow up the
        # bounding box of the whole fluid (and with it the voxel count).
        reach = self.h * self.k_r ** (2.0 / 3.0) if anisotropic else self.h
        parts = []
        for lo, hi in self._clusters(pos, reach):
            parts.append(self._mesh_box(n, lo - reach, hi + reach, iso))
        parts = [p for p in parts if len(p[1])]
        if not parts:
            return empty
        offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        verts = np.concatenate([p[0] for p in parts])
        faces = np.concatenate([p[1] + o for p, o in zip(parts, offsets)])
        normals = np.concatenate([p[2] for p in parts])
        return verts, faces, normals

    @staticmethod
    def _clusters(pos, reach):
        """Bounding boxes of groups of particles whose kernels can overlap (coarse-grid components)."""
        from scipy import ndimage

        cell = 2.0 * reach
        lo = pos.min(0)
        ijk = np.floor((pos - lo) / cell).astype(np.int64)
        occ = np.zeros(ijk.max(0) + 1, dtype=bool)
        occ[tuple(ijk.T)] = True
        labels, count = ndimage.label(occ, structure=np.ones((3, 3, 3), bool))
        lab = labels[tuple(ijk.T)] - 1
        boxes = []
        for c in range(count):
            p = pos[lab == c]
            boxes.append((p.min(0), p.max(0)))
        return boxes

    def _mesh_box(self, n, lo, hi, iso):
        from skimage import measure

        voxel = self.voxel
        dims = np.ceil((hi - lo) / voxel).astype(int) + 1
        while int(np.prod(dims)) > self.max_voxels:  # only very large splashes get a coarser grid
            voxel *= 1.15
            dims = np.ceil((hi - lo) / voxel).astype(int) + 1
        nx, ny, nz = (int(d) for d in dims)
        self._clear(nx * ny * nz)
        self._splat(n, ti.math.vec3(*lo.tolist()), voxel, nx, ny, nz)
        vol = self.phi.to_numpy()[: nx * ny * nz].reshape(nz, ny, nx).transpose(2, 1, 0)
        if vol.max() < iso:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32)
        verts, faces, normals, _ = measure.marching_cubes(vol, level=iso, spacing=(voxel,) * 3,
                                                          allow_degenerate=False)
        faces = np.ascontiguousarray(faces[:, ::-1], np.int32)  # outward winding
        return (verts + lo).astype(np.float32), faces, normals.astype(np.float32)

    # ------------------------------------------------------------------ kernels
    @ti.kernel
    def _anisotropy(self, n: ti.i32, aniso: ti.i32):
        g = self.grid
        for i in range(n):
            xi = self.x[i]
            wsum = 0.0
            mean = ti.Vector([0.0, 0.0, 0.0])
            cnt = 0
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                cc = c + off
                if g.valid(cc):
                    cid = g.cell_index(cc)
                    for k in range(g.cell_start[cid], g.cell_start[cid + 1]):
                        j = g.sorted_id[k]
                        d = (xi - self.x[j]).norm()
                        if d < self.R:
                            wt = 1.0 - (d / self.R) ** 3
                            wsum += wt
                            mean += wt * self.x[j]
                            cnt += 1
            mean /= wsum
            cov = ti.Matrix.zero(ti.f32, 3, 3)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                cc = c + off
                if g.valid(cc):
                    cid = g.cell_index(cc)
                    for k in range(g.cell_start[cid], g.cell_start[cid + 1]):
                        j = g.sorted_id[k]
                        d = (xi - self.x[j]).norm()
                        if d < self.R:
                            wt = 1.0 - (d / self.R) ** 3
                            e = self.x[j] - mean
                            cov += wt * e.outer_product(e)
            cov /= wsum
            self.xbar[i] = (1.0 - self.lam) * xi + self.lam * mean

            sig = ti.Vector([1.0, 1.0, 1.0])
            Q = ti.Matrix.identity(ti.f32, 3)
            if aniso == 1 and cnt > self.n_eps:
                U, S, V = ti.svd(cov)
                s0 = ti.sqrt(ti.max(ti.abs(S[0, 0]), 1e-20))
                s1 = ti.sqrt(ti.max(ti.abs(S[1, 1]), 1e-20))
                s2 = ti.sqrt(ti.max(ti.abs(S[2, 2]), 1e-20))
                smax = ti.max(s0, ti.max(s1, s2))
                s0 = ti.max(s0, smax / self.k_r)
                s1 = ti.max(s1, smax / self.k_r)
                s2 = ti.max(s2, smax / self.k_r)
                scale = ti.pow(s0 * s1 * s2, 1.0 / 3.0)
                sig = ti.Vector([s0, s1, s2]) / scale
                Q = U
            elif cnt <= self.n_eps:
                sig = ti.Vector([self.k_n, self.k_n, self.k_n])
            inv = ti.Matrix([[1.0 / sig[0], 0.0, 0.0], [0.0, 1.0 / sig[1], 0.0], [0.0, 0.0, 1.0 / sig[2]]])
            G = Q @ inv @ Q.transpose() / self.h
            self.G[i] = G
            self.detG[i] = 1.0 / (sig[0] * sig[1] * sig[2] * self.h ** 3)
            self.extent[i] = self.h * ti.max(sig[0], ti.max(sig[1], sig[2]))

    @ti.kernel
    def _clear(self, m: ti.i32):
        for k in range(m):
            self.phi[k] = 0.0

    @ti.kernel
    def _splat(self, n: ti.i32, lo: ti.math.vec3, dx: ti.f32, nx: ti.i32, ny: ti.i32, nz: ti.i32):
        for i in range(n):
            c = self.xbar[i]
            G = self.G[i]
            amp = self.volume * self.detG[i] * self.norm
            e = self.extent[i]
            i0 = ti.max(0, ti.cast(ti.floor((c - e - lo) / dx), ti.i32))
            i1 = ti.min(ti.Vector([nx - 1, ny - 1, nz - 1]), ti.cast(ti.ceil((c + e - lo) / dx), ti.i32))
            for a in range(i0[0], i1[0] + 1):
                for b in range(i0[1], i1[1] + 1):
                    for d in range(i0[2], i1[2] + 1):
                        p = lo + dx * ti.Vector([a, b, d])
                        q2 = (G @ (p - c)).norm_sqr()
                        if q2 < 1.0:
                            t = 1.0 - q2
                            self.phi[a + nx * (b + ny * d)] += amp * t * t * t


def taubin_smooth(verts, faces, iterations=8, lam=0.5, mu=-0.53):
    """Volume-preserving low-pass filter (Taubin 1995) on the uniform graph Laplacian."""
    import scipy.sparse as sp

    n = len(verts)
    if n == 0 or iterations == 0:
        return verts
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sp.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1.0
    W = sp.diags(1.0 / deg) @ A
    v = verts.astype(np.float64)
    for _ in range(iterations):
        v = v + lam * (W @ v - v)
        v = v + mu * (W @ v - v)
    return v.astype(np.float32)


def vertex_normals(verts, faces):
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def write_ply(path, verts, faces, normals=None):
    """Binary little-endian PLY (Blender's importer reads normals if present)."""
    n, m = len(verts), len(faces)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    vdt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if normals is not None:
        header += ["property float nx", "property float ny", "property float nz"]
        vdt += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    header += [f"element face {m}", "property list uchar int vertex_indices", "end_header"]
    v = np.empty(n, dtype=vdt)
    v["x"], v["y"], v["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    if normals is not None:
        v["nx"], v["ny"], v["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    f = np.empty(m, dtype=[("n", "u1"), ("i", "<i4", (3,))])
    f["n"] = 3
    f["i"] = faces
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(v.tobytes())
        fh.write(f.tobytes())


def frame_list(spec: str):
    """'0:390:2,390:480:1' -> sorted unique frame numbers (python range semantics per segment)."""
    frames = set()
    for seg in spec.split(","):
        a, b, c = (int(v) for v in seg.split(":"))
        frames.update(range(a, b, c))
    return sorted(frames)


def fluid_count(npz_path) -> int:
    """Number of fluid particles in an exported frame, read from the .npy header only."""
    import zipfile

    with zipfile.ZipFile(npz_path) as z, z.open("fluid_x.npy") as fh:
        major, _ = np.lib.format.read_magic(fh)
        read_header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, _, _ = read_header(fh)
    return int(shape[0])


def main():
    import argparse
    import json
    import time

    ap = argparse.ArgumentParser(description="Reconstruct the water surface of every exported frame")
    ap.add_argument("sim_dir")
    ap.add_argument("--frames", default=None, help="start:stop:step[,start:stop:step...] (default: all)")
    ap.add_argument("--voxel", type=float, default=DEFAULT_VOXEL, help="voxel size in particle radii")
    ap.add_argument("--kernel", type=float, default=DEFAULT_KERNEL, help="kernel support in particle spacings")
    ap.add_argument("--iso", type=float, default=DEFAULT_ISO)
    ap.add_argument("--smooth", type=int, default=DEFAULT_SMOOTH, help="Taubin smoothing iterations")
    ap.add_argument("--isotropic", action="store_true", help="baseline: isotropic kernels")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--arch", default="gpu")
    args = ap.parse_args()

    from acgsim import ti_setup

    ti_setup.init(args.arch)
    sim = Path(args.sim_dir)
    meta = json.loads((sim / "scene.json").read_text())
    files = sorted((sim / "frames").glob("*.npz"))
    if args.frames:
        wanted = frame_list(args.frames)
        files = [f for f in files if int(f.stem) in wanted]
    out = sim / "mesh"
    out.mkdir(exist_ok=True)
    if args.skip_existing:
        files = [f for f in files if not (out / f"fluid_{f.stem}.ply").exists()]
    if not files:
        return
    cap = max(fluid_count(f) for f in files) + 1024
    r = meta["radius"]
    rec = AnisotropicReconstructor(r, cap, meta["domain"]["min"], meta["domain"]["max"],
                                   voxel=args.voxel * r, kernel_scale=args.kernel)
    for f in files:
        t0 = time.perf_counter()
        pos = np.load(f)["fluid_x"]
        v, fc, nrm = rec.reconstruct(pos, iso=args.iso, anisotropic=not args.isotropic)
        if args.smooth and len(fc):
            v = taubin_smooth(v, fc, args.smooth)
            nrm = vertex_normals(v, fc)
        write_ply(out / f"fluid_{f.stem}.ply", v, fc, nrm)
        print(f"[recon] {f.stem}: {len(pos)} particles -> {len(fc)} triangles "
              f"({time.perf_counter() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
