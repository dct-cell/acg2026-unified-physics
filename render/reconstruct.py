"""Water surface reconstruction from particles, on the GPU: anisotropic kernels (Yu & Turk 2013) and
the treatments that make a particle surface look like water.

Per frame:
  1. mirror particles (optional, --ghosts deck tub): particles closer than the kernel support to
     the named colliders are mirrored across the collider surface, with a weight that fades with
     the distance. Water then meets a wall or the deck with a closed surface instead of a rounded
     rim, and a one-particle film on the deck becomes a continuous sheet. The mirrored field lies
     inside the solid, where its opaque surface hides it.
  2. statistics over the neighbourhood (radius R) of every particle: weighted mean and covariance
     (weights 1 - (d/R)^3), neighbour count, and the activity a_i, the speed of the water there (the
     neighbours' mean velocity). Still water has a_i at the solver's noise floor (cm/s); a falling
     ball, a splash or a stream has m/s. (The spread of the velocities about their mean is no measure:
     water moving as a whole, the falling ball or a sheet thrown off a splash, has none of it, and
     smoothed like still water it turns into jelly.)
  3. kernels (Yu & Turk): centre xbar = (1 - lambda) x + lambda mean; principal radii from the
     covariance's SVD, clamped to sigma_max / k_r and normalised to unit volume; particles with few
     neighbours get a smaller isotropic kernel. Particles with very few neighbours (droplets, and
     one-particle filaments that a real liquid would long have pinched into droplets) can be left
     out of the surface and written as droplets instead (--droplets N).
  4. per spatial cluster, splat phi = sum_i V det(G_i) P(|G_i (x - xbar_i)|) (P: unit-support poly6,
     so phi ~ 1 in the bulk) and the activity field A = sum_i a_i (same weights) on a dense grid.
  5. calm smoothing (optional, --calm-blur sigma): the particles leave bumps a few spacings wide on
     still water (PBF's noise floor), which shows as a hammered surface. Where the water is calm
     (A / phi below the activity range), phi is blended towards a Gaussian blur of itself (sigma 1.5
     spacings leaves 17 % of a bump 5 spacings wide); splashes stay untouched. Within a band of the
     colliders that are not mirrored, nothing is blurred (a thin film there would fade away).
  6. marching cubes on phi = iso (scikit-image, only in cubes that cross the iso level), Taubin
     smoothing, and per-vertex velocities interpolated from the particles (for motion blur).

With the optional treatments off, the result is the plain Yu & Turk surface.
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
MAX_VOXELS = 200_000_000
VERTEX_CHUNK = 1 << 21  # vertices per velocity-interpolation launch


@ti.data_oriented
class AnisotropicReconstructor:
    def __init__(self, radius: float, capacity: int, voxel: float, kernel_scale: float = DEFAULT_KERNEL,
                 smoothing: float = 0.9, k_r: float = 4.0, k_n: float = 0.5, n_eps: int = 12,
                 stats_radius: float = 2.0, max_voxels: int = MAX_VOXELS, colliders=None, ghosts=(),
                 calm_blur: float = 0.0, calm_speeds=(0.05, 0.25), droplet_neighbours: int = 0):
        """`colliders`: acgsim.physics.colliders.ColliderShapes; `ghosts`: indices of the colliders to
        mirror across; calm_blur: blur sigma in particle spacings (0: off); droplet_neighbours: particles
        with fewer neighbours become droplets (0: off)."""
        if max_voxels >= 2 ** 31:
            raise ValueError("max_voxels must stay below 2^31 (32-bit voxel indices)")
        self.r = float(radius)
        self.spacing = 2.0 * self.r
        self.R = stats_radius * self.spacing      # neighbourhood radius for statistics
        self.h = kernel_scale * self.spacing      # isotropic kernel support of the field
        self.voxel = float(voxel)
        self.lam = smoothing
        self.k_r = k_r
        self.k_n = k_n
        self.n_eps = n_eps
        self.capacity = capacity
        self.max_voxels = max_voxels
        self.colliders = colliders
        self.ghost_ids = tuple(int(g) for g in ghosts) if colliders is not None else ()
        self.blur_ids = tuple(c for c in range(colliders.count) if c not in self.ghost_ids) \
            if colliders is not None else ()
        self.calm_blur = float(calm_blur)
        self.calm_lo, self.calm_hi = (float(v) for v in calm_speeds)
        self.drop_n = int(droplet_neighbours)
        # unit-support poly6 normalisation: integral over the unit ball of (1-q^2)^3 = 32 pi / 105
        self.norm = 105.0 / (32.0 * math.pi)
        self.volume = self.spacing ** 3
        self.ghost_cut = self.h  # mirror particles closer than one kernel support to a wall

        n_max = capacity * (2 if self.ghost_ids else 1)
        self.n_max = n_max
        self.x = ti.Vector.field(3, float, shape=n_max)
        self.v = ti.Vector.field(3, float, shape=n_max)
        self.xbar = ti.Vector.field(3, float, shape=n_max)
        self.G = ti.Matrix.field(3, 3, float, shape=n_max)
        self.amp = ti.field(float, shape=n_max)         # kernel amplitude (0: not part of the surface)
        self.ext = ti.Vector.field(3, float, shape=n_max)  # half extent of the kernel's bounding box
        self.act = ti.field(float, shape=n_max)
        self.fade = ti.field(float, shape=n_max)        # 1 for particles, < 1 for mirrored ones
        self.src = ti.field(ti.i32, shape=n_max)        # the particle a mirror particle copies
        self.drop = ti.field(ti.i32, shape=n_max)
        self.order = ti.field(ti.i32, shape=n_max)      # surface particles grouped by cluster
        self.n_ghosts = ti.field(ti.i32, shape=())
        self.phi = ti.field(float, shape=max_voxels)
        self.act_f = ti.field(float, shape=max_voxels if self.calm_blur > 0 else 1)
        self.tmp = [ti.field(float, shape=max_voxels if self.calm_blur > 0 else 1) for _ in range(2)]
        self.grid = NeighborGrid(n_max, self.R)
        self.vx = ti.Vector.field(3, float, shape=VERTEX_CHUNK)
        self.vv = ti.Vector.field(3, float, shape=VERTEX_CHUNK)

    # ------------------------------------------------------------------ public
    def reconstruct(self, pos: np.ndarray, vel: np.ndarray = None, iso: float = DEFAULT_ISO,
                    anisotropic: bool = True, smooth: int = 0) -> dict:
        """The water surface of one frame: vertices, faces, normals, velocity (per vertex, if `vel`
        is given), and the droplets taken out of the surface (droplet_x, droplet_v)."""
        n = len(pos)
        out = {"vertices": np.zeros((0, 3), np.float32), "faces": np.zeros((0, 3), np.int32),
               "normals": np.zeros((0, 3), np.float32), "velocity": np.zeros((0, 3), np.float32),
               "droplet_x": np.zeros((0, 3), np.float32), "droplet_v": np.zeros((0, 3), np.float32)}
        if n < 4:
            return out
        if n > self.capacity:
            raise ValueError("too many particles for this reconstructor")
        vel = np.zeros_like(pos) if vel is None else vel
        pad = np.zeros((self.n_max, 3), np.float32)
        pad[:n] = pos
        self.x.from_numpy(pad)
        pad[:n] = vel
        self.v.from_numpy(pad)
        self._reset(n)
        if self.ghost_ids:
            self._mirror(n)
        total = n + int(self.n_ghosts[None])
        self.grid.build(self.x, total)
        self._statistics(total, 1 if anisotropic else 0)
        self._drop_mirrors(n, total)

        amp = self.amp.to_numpy()[:total]
        drops = self.drop.to_numpy()[:n].astype(bool)
        if drops.any():
            out["droplet_x"], out["droplet_v"] = pos[drops].astype(np.float32), vel[drops].astype(np.float32)
        keep = np.nonzero(amp > 0.0)[0]
        if len(keep) < 4:
            return out
        centres = self.xbar.to_numpy()[keep]
        ext = self.ext.to_numpy()[keep]
        parts = [self._mesh_cluster(idx, lo, hi, iso) for idx, lo, hi in self._clusters(keep, centres, ext)]
        parts = [p for p in parts if len(p[1])]
        if not parts:
            return out
        offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
        verts = np.concatenate([p[0] for p in parts])
        faces = np.concatenate([p[1] + o for p, o in zip(parts, offsets)])
        normals = np.concatenate([p[2] for p in parts])
        if smooth:
            verts = taubin_smooth(verts, faces, smooth)
            normals = vertex_normals(verts, faces)
        out.update(vertices=verts, faces=faces, normals=normals, velocity=self._vertex_velocity(verts))
        return out

    # ------------------------------------------------------------------ host side
    def _clusters(self, keep, centres, ext):
        """Groups of surface particles whose kernels can overlap (components of a coarse grid), each
        with the bounding box of its kernels. Particles of other clusters are never splatted into a
        cluster's box, so a droplet inside a ring of water is not meshed twice."""
        from scipy import ndimage

        cell = 2.0 * float(ext.max())
        lo = centres.min(0)
        ijk = np.floor((centres - lo) / cell).astype(np.int64)
        occ = np.zeros(ijk.max(0) + 1, dtype=bool)
        occ[tuple(ijk.T)] = True
        labels, count = ndimage.label(occ, structure=np.ones((3, 3, 3), bool))
        lab = labels[tuple(ijk.T)] - 1
        order = np.argsort(lab, kind="stable")
        bounds = np.searchsorted(lab[order], np.arange(count + 1))
        pad = np.zeros(self.n_max, np.int32)
        pad[: len(order)] = keep[order]
        self.order.from_numpy(pad)
        for c in range(count):
            sel = order[bounds[c]:bounds[c + 1]]
            yield (int(bounds[c]), int(bounds[c + 1] - bounds[c])), \
                (centres[sel] - ext[sel]).min(0), (centres[sel] + ext[sel]).max(0)

    def _mesh_cluster(self, idx, lo, hi, iso):
        from skimage import measure

        start, count = idx
        voxel = self.voxel
        lo = lo - voxel
        dims = np.ceil((hi + voxel - lo) / voxel).astype(int) + 1
        while int(np.prod(dims)) > self.max_voxels:  # only very large splashes get a coarser grid
            voxel *= 1.15
            dims = np.ceil((hi + voxel - lo) / voxel).astype(int) + 1
        nx, ny, nz = (int(d) for d in dims)
        m = nx * ny * nz
        corner = ti.math.vec3(*lo.tolist())
        self._clear(m)
        self._splat(start, count, corner, voxel, nx, ny, nz)
        if self.calm_blur > 0.0:
            self._calm_smooth(corner, voxel, nx, ny, nz)
        vol = np.empty(m, np.float32)
        mask = np.empty(m, np.uint8)
        self._read_box(vol, mask, iso, nx, ny, nz)
        if not mask.any():
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.float32)
        vol = vol.reshape(nz, ny, nx).transpose(2, 1, 0)
        mask = mask.reshape(nz, ny, nx).transpose(2, 1, 0).astype(bool)
        verts, faces, normals, _ = measure.marching_cubes(vol, level=iso, spacing=(voxel,) * 3,
                                                          allow_degenerate=False, mask=mask)
        faces = np.ascontiguousarray(faces[:, ::-1], np.int32)  # outward winding
        return (verts + lo).astype(np.float32), faces, normals.astype(np.float32)

    def _calm_smooth(self, corner, dx, nx, ny, nz):
        sigma = self.calm_blur * self.spacing / dx
        radius = int(math.ceil(3.0 * sigma))
        a, b = self.tmp
        self._blur(self.phi, a, nx, ny, nz, 0, sigma, radius)
        self._blur(a, b, nx, ny, nz, 1, sigma, radius)
        self._blur(b, a, nx, ny, nz, 2, sigma, radius)
        self._blend(a, corner, dx, nx, ny, nz)

    def _vertex_velocity(self, verts):
        vel = np.zeros_like(verts)
        for s in range(0, len(verts), VERTEX_CHUNK):
            chunk = verts[s:s + VERTEX_CHUNK]
            pad = np.zeros((VERTEX_CHUNK, 3), np.float32)
            pad[: len(chunk)] = chunk
            self.vx.from_numpy(pad)
            self._interpolate(len(chunk))
            vel[s:s + len(chunk)] = self.vv.to_numpy()[: len(chunk)]
        return vel

    # ------------------------------------------------------------------ kernels
    @ti.kernel
    def _reset(self, n: ti.i32):
        self.n_ghosts[None] = 0
        for i in range(n):
            self.fade[i] = 1.0
            self.src[i] = i

    @ti.kernel
    def _mirror(self, n: ti.i32):
        """Mirror particles across the ghost colliders, weighted by 1 - smoothstep(distance / cut)."""
        for i in range(n):
            for gi in ti.static(self.ghost_ids):
                dist, nrm = self.colliders.sdf(gi, self.x[i])
                if 0.0 <= dist < self.ghost_cut:
                    k = n + ti.atomic_add(self.n_ghosts[None], 1)
                    if k < self.n_max:
                        self.x[k] = self.x[i] - 2.0 * dist * nrm
                        self.v[k] = self.v[i] - 2.0 * self.v[i].dot(nrm) * nrm
                        t = dist / self.ghost_cut
                        self.fade[k] = 1.0 - t * t * (3.0 - 2.0 * t)
                        self.src[k] = i
        if self.n_ghosts[None] > self.n_max - n:
            self.n_ghosts[None] = self.n_max - n

    @ti.kernel
    def _statistics(self, total: ti.i32, aniso: ti.i32):
        g = self.grid
        for i in range(total):
            xi = self.x[i]
            wsum = 0.0
            mean = ti.Vector([0.0, 0.0, 0.0])
            vmean = ti.Vector([0.0, 0.0, 0.0])
            cnt = 0
            c = g.cell_coord(xi)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for k in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    j = g.sorted_id[k]
                    d = (xi - self.x[j]).norm()
                    if d < self.R:
                        wt = 1.0 - (d / self.R) ** 3
                        wsum += wt
                        mean += wt * self.x[j]
                        vmean += wt * self.v[j]
                        cnt += 1
            mean /= wsum
            vmean /= wsum
            cov = ti.Matrix.zero(float, 3, 3)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for k in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    j = g.sorted_id[k]
                    d = (xi - self.x[j]).norm()
                    if d < self.R:
                        wt = 1.0 - (d / self.R) ** 3
                        e = self.x[j] - mean
                        cov += wt * e.outer_product(e)
            cov /= wsum
            self.act[i] = vmean.norm()
            self.xbar[i] = (1.0 - self.lam) * xi + self.lam * mean

            sig = ti.Vector([1.0, 1.0, 1.0])
            Q = ti.Matrix.identity(float, 3)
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
            self.G[i] = Q @ inv @ Q.transpose() / self.h
            for a in ti.static(range(3)):  # tight box of the ellipsoid: h sqrt(sum_k (Q_ak sigma_k)^2)
                self.ext[i][a] = self.h * ti.sqrt((Q[a, 0] * sig[0]) ** 2 + (Q[a, 1] * sig[1]) ** 2
                                                  + (Q[a, 2] * sig[2]) ** 2)
            dropped = ti.static(self.drop_n > 0) and cnt - 1 < self.drop_n  # cnt counts the particle itself
            self.drop[i] = 1 if dropped else 0
            self.amp[i] = 0.0 if dropped else self.fade[i] * self.volume * self.norm / (
                sig[0] * sig[1] * sig[2] * self.h ** 3)

    @ti.kernel
    def _drop_mirrors(self, n: ti.i32, total: ti.i32):
        """Mirror particles follow their particle: no surface where it became a droplet."""
        for k in range(n, total):
            if self.drop[self.src[k]] == 1:
                self.amp[k] = 0.0
            self.drop[k] = 0

    @ti.kernel
    def _clear(self, m: ti.i32):
        for k in range(m):
            self.phi[k] = 0.0
            if ti.static(self.calm_blur > 0.0):
                self.act_f[k] = 0.0

    @ti.kernel
    def _splat(self, start: ti.i32, count: ti.i32, lo: ti.math.vec3, dx: float, nx: ti.i32, ny: ti.i32, nz: ti.i32):
        for s in range(start, start + count):
            i = self.order[s]
            c = self.xbar[i]
            G = self.G[i]
            amp = self.amp[i]
            e = self.ext[i]
            i0 = ti.max(0, ti.cast(ti.floor((c - e - lo) / dx), ti.i32))
            i1 = ti.min(ti.Vector([nx - 1, ny - 1, nz - 1]), ti.cast(ti.ceil((c + e - lo) / dx), ti.i32))
            for a in range(i0[0], i1[0] + 1):
                for b in range(i0[1], i1[1] + 1):
                    for d in range(i0[2], i1[2] + 1):
                        p = lo + dx * ti.Vector([a, b, d])
                        q2 = (G @ (p - c)).norm_sqr()
                        if q2 < 1.0:
                            t = 1.0 - q2
                            w = amp * t * t * t
                            self.phi[a + nx * (b + ny * d)] += w
                            if ti.static(self.calm_blur > 0.0):
                                self.act_f[a + nx * (b + ny * d)] += w * self.act[i]

    @ti.kernel
    def _blur(self, src: ti.template(), dst: ti.template(), nx: ti.i32, ny: ti.i32, nz: ti.i32, axis: ti.i32,
              sigma: float, radius: ti.i32):
        """One pass of a separable Gaussian blur along `axis` (values outside the box count as 0)."""
        for a, b, d in ti.ndrange(nx, ny, nz):
            acc = 0.0
            wsum = 0.0
            for t in range(-radius, radius + 1):
                wt = ti.exp(-0.5 * (t / sigma) ** 2)
                wsum += wt
                qa = a + (t if axis == 0 else 0)
                qb = b + (t if axis == 1 else 0)
                qd = d + (t if axis == 2 else 0)
                if 0 <= qa < nx and 0 <= qb < ny and 0 <= qd < nz:
                    acc += wt * src[qa + nx * (qb + ny * qd)]
            dst[a + nx * (b + ny * d)] = acc / wsum

    @ti.kernel
    def _blend(self, blurred: ti.template(), lo: ti.math.vec3, dx: float, nx: ti.i32, ny: ti.i32, nz: ti.i32):
        """phi -> phi + calm (blur(phi) - phi): calm = 1 below the activity range, 0 above it, and 0 within
        two spacings of colliders that are not mirrored."""
        for a, b, d in ti.ndrange(nx, ny, nz):
            k = a + nx * (b + ny * d)
            ph = self.phi[k]
            act = self.act_f[k] / ti.max(ph, 1e-6)
            t = ti.min(ti.max((act - self.calm_lo) / (self.calm_hi - self.calm_lo), 0.0), 1.0)
            calm = 1.0 - t * t * (3.0 - 2.0 * t)
            if ti.static(len(self.blur_ids) > 0):
                p = lo + dx * ti.Vector([a, b, d])
                for ci in ti.static(self.blur_ids):
                    dist, _ = self.colliders.sdf(ci, p)
                    u = ti.min(ti.max(dist / (2.0 * self.spacing), 0.0), 1.0)
                    calm *= u * u * (3.0 - 2.0 * u)
            self.phi[k] = ph + calm * (blurred[k] - ph)

    @ti.kernel
    def _read_box(self, vol: ti.types.ndarray(), mask: ti.types.ndarray(), iso: float, nx: ti.i32, ny: ti.i32,
                  nz: ti.i32):
        """Copy the box out (only this box, not the whole field) and mark where marching cubes must run.
        scikit-image processes a cube only if all eight corners are marked, so a voxel is marked when
        its 3x3x3 neighbourhood (which contains every cube it is a corner of) straddles iso."""
        for a, b, d in ti.ndrange(nx, ny, nz):
            k = a + nx * (b + ny * d)
            vol[k] = self.phi[k]
            lo_v = self.phi[k]
            hi_v = lo_v
            for o in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                qa = ti.min(ti.max(a + o[0], 0), nx - 1)
                qb = ti.min(ti.max(b + o[1], 0), ny - 1)
                qd = ti.min(ti.max(d + o[2], 0), nz - 1)
                val = self.phi[qa + nx * (qb + ny * qd)]
                lo_v = ti.min(lo_v, val)
                hi_v = ti.max(hi_v, val)
            mask[k] = ti.u8(1) if lo_v <= iso and iso <= hi_v else ti.u8(0)

    @ti.kernel
    def _interpolate(self, m: ti.i32):
        """Velocity at the vertices: neighbouring particles' velocities, weighted (1 - (d/R)^2)^3."""
        g = self.grid
        for s in range(m):
            p = self.vx[s]
            acc = ti.Vector([0.0, 0.0, 0.0])
            wsum = 0.0
            c = g.cell_coord(p)
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                bk = g.bucket(c + off)
                for k in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
                    j = g.sorted_id[k]
                    q = 1.0 - (p - self.x[j]).norm_sqr() / (self.R * self.R)
                    if q > 0.0:
                        wt = q * q * q
                        acc += wt * self.v[j]
                        wsum += wt
            self.vv[s] = acc / wsum if wsum > 0.0 else ti.Vector([0.0, 0.0, 0.0])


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


def main():
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Reconstruct the water surface of every exported frame")
    ap.add_argument("sim_dir")
    ap.add_argument("--frames", default=None, help="start:stop:step[,start:stop:step...] (default: all)")
    ap.add_argument("--out", default="mesh", help="output directory inside sim_dir (one per parameter set)")
    ap.add_argument("--voxel", type=float, default=DEFAULT_VOXEL, help="voxel size in particle radii")
    ap.add_argument("--kernel", type=float, default=DEFAULT_KERNEL, help="kernel support in particle spacings")
    ap.add_argument("--iso", type=float, default=DEFAULT_ISO)
    ap.add_argument("--smooth", type=int, default=DEFAULT_SMOOTH, help="Taubin smoothing iterations")
    ap.add_argument("--isotropic", action="store_true", help="baseline: isotropic kernels")
    ap.add_argument("--kr", type=float, default=4.0, help="largest anisotropy of a kernel")
    ap.add_argument("--centre-smoothing", type=float, default=0.9, help="lambda of the kernel centres")
    ap.add_argument("--stats-radius", type=float, default=2.0, help="neighbourhood for statistics, in spacings")
    ap.add_argument("--ghosts", nargs="*", default=[], help="names of colliders to mirror particles across")
    ap.add_argument("--calm-blur", type=float, default=0.0, help="blur sigma on calm water, in spacings (0: off)")
    ap.add_argument("--calm-speeds", type=float, nargs=2, default=(0.05, 0.25),
                    help="activity (m/s) below which water is calm, above which it is not smoothed")
    ap.add_argument("--droplets", type=int, default=0, help="particles with fewer neighbours become droplets")
    ap.add_argument("--max-voxels", type=int, default=MAX_VOXELS)
    ap.add_argument("--scene-surface", action="store_true",
                    help="take every surface parameter from the scene's render settings (with --look / --set), "
                         "as make_video.py does")
    ap.add_argument("--look", nargs="*", default=[], help="look files, as for the renderer (with --scene-surface)")
    ap.add_argument("--set", nargs="*", default=[], help="single render settings (with --scene-surface)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--force", action="store_true", help="write into a directory made with other parameters")
    ap.add_argument("--arch", default="gpu")
    args = ap.parse_args()

    from acgsim import ti_setup
    from acgsim.config import Stamp, parse_frames
    from acgsim.export import frame_files, load_frame, load_meta, npz_shape, save_npz, write_ply

    sim = Path(args.sim_dir)
    meta = load_meta(sim)
    files = frame_files(sim)
    if args.scene_surface:
        from render.blender.acgblend.settings import resolve

        for key, value in resolve(meta.get("render", {}), args.look, args.set)["surface"].items():
            if key != "dir":
                setattr(args, key, value)
    if args.frames:
        files = {f: files[f] for f in parse_frames(args.frames) if f in files}
    out = sim / args.out
    params = {k: getattr(args, k) for k in ("voxel", "kernel", "iso", "smooth", "isotropic", "kr",
                                            "centre_smoothing", "stats_radius", "ghosts", "calm_blur",
                                            "calm_speeds", "droplets")}
    Stamp(out, params).check(has_files=any(out.glob("fluid_*.ply")), force=args.force)
    if args.skip_existing and not args.force:
        files = {f: p for f, p in files.items() if not (out / f"fluid_{f:05d}.ply").exists()}
    if not files:
        return
    ti_setup.init(args.arch)
    from acgsim.physics.colliders import ColliderShapes

    names = [c["name"] for c in meta["colliders"]]
    unknown = set(args.ghosts) - set(names)
    if unknown:
        raise SystemExit(f"no collider named {sorted(unknown)} (the scene has {names})")
    colliders = ColliderShapes.from_metadata(meta["colliders"]) if meta["colliders"] else None
    cap = max(npz_shape(p, "fluid_x")[0] for p in files.values()) + 1024
    r = meta["radius"]
    rec = AnisotropicReconstructor(r, cap, voxel=args.voxel * r, kernel_scale=args.kernel, k_r=args.kr,
                                   smoothing=args.centre_smoothing, stats_radius=args.stats_radius,
                                   max_voxels=args.max_voxels, colliders=colliders,
                                   ghosts=[names.index(g) for g in args.ghosts], calm_blur=args.calm_blur,
                                   calm_speeds=args.calm_speeds, droplet_neighbours=args.droplets)
    for f, path in sorted(files.items()):
        t0 = time.perf_counter()
        fr = load_frame(path)
        s = rec.reconstruct(fr["fluid_x"], fr.get("fluid_v"), iso=args.iso, anisotropic=not args.isotropic,
                            smooth=args.smooth)
        write_ply(out / f"fluid_{f:05d}.ply", s["vertices"], s["faces"], s["normals"], {"velocity": s["velocity"]})
        if args.droplets:
            save_npz(out / f"drops_{f:05d}.npz", {"x": s["droplet_x"], "v": s["droplet_v"]})
        print(f"[recon] {f:05d}: {len(fr['fluid_x'])} particles -> {len(s['faces'])} triangles, "
              f"{len(s['droplet_x'])} droplets ({time.perf_counter() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
