"""Uniform-grid neighbour search built with a GPU counting sort.

build() runs four passes over the particles / cells:

    1. clear     cell_start[:] = 0
    2. histogram every particle finds its cell c and atomically increments cell_start[c];
                 the value returned by the atomic add is the particle's rank inside its cell
    3. scan      exclusive prefix sum over the cell counts -> first sorted slot of every cell
    4. scatter   sorted_id[cell_start[c] + rank] = particle index

Afterwards the particles of cell c occupy the sorted slots [cell_start[c], cell_start[c+1]),
so a neighbour query visits the 3x3x3 block of cells around a particle. With cell size equal
to the interaction radius this is O(N) instead of the O(N^2) all-pairs test.
"""


import numpy as np
import taichi as ti

from .scan import ExclusiveScan


@ti.data_oriented
class NeighborGrid:
    def __init__(self, capacity: int, domain_min, domain_max, cell_size: float):
        lo = np.asarray(domain_min, dtype=np.float64)
        hi = np.asarray(domain_max, dtype=np.float64)
        dims = np.maximum(1, np.ceil((hi - lo) / cell_size).astype(np.int64))

        self.capacity = int(capacity)
        self.cell_size = float(cell_size)
        self.inv_cell = 1.0 / float(cell_size)
        self.origin = ti.math.vec3(*lo.tolist())
        self.dims = ti.math.ivec3(*dims.tolist())
        self.dims_py = tuple(int(d) for d in dims)
        self.n_cells = int(np.prod(dims))
        if self.n_cells > 64_000_000:
            raise ValueError(f"grid too large ({self.dims_py}); enlarge the cell or shrink the domain")

        self.cell_start = ti.field(ti.i32, shape=self.n_cells + 1)
        self.particle_cell = ti.field(ti.i32, shape=self.capacity)
        self.particle_rank = ti.field(ti.i32, shape=self.capacity)
        self.sorted_id = ti.field(ti.i32, shape=self.capacity)
        self.scan = ExclusiveScan(self.n_cells + 1)
        self.n = 0

    # ------------------------------------------------------------------ host API
    def build(self, pos, n: int, active=None) -> None:
        """Sort particles 0..n-1 of the vec3 field `pos` into cells.

        If `active` (i32 field) is given, particles with active == 0 go to a sentinel bucket after
        the last cell, which no neighbour query ever visits.
        """
        self.n = int(n)
        self._clear()
        if active is None:
            self._histogram(pos, self.n)
        else:
            self._histogram_active(pos, active, self.n)
        self.scan.run(self.cell_start)
        self._scatter(self.n)

    @ti.kernel
    def gather(self, src: ti.template(), dst: ti.template(), n: ti.i32):
        """dst[k] = src[sorted_id[k]]: copy per-particle data into cell order."""
        for k in range(n):
            dst[k] = src[self.sorted_id[k]]

    # ------------------------------------------------------------------ kernels
    @ti.kernel
    def _clear(self):
        for c in self.cell_start:
            self.cell_start[c] = 0

    @ti.kernel
    def _histogram(self, pos: ti.template(), n: ti.i32):
        for i in range(n):
            c = self.cell_index(self.cell_coord(pos[i]))
            self.particle_cell[i] = c
            self.particle_rank[i] = ti.atomic_add(self.cell_start[c], 1)

    @ti.kernel
    def _histogram_active(self, pos: ti.template(), active: ti.template(), n: ti.i32):
        for i in range(n):
            c = self.n_cells
            if active[i] != 0:
                c = self.cell_index(self.cell_coord(pos[i]))
            self.particle_cell[i] = c
            self.particle_rank[i] = ti.atomic_add(self.cell_start[c], 1)

    @ti.kernel
    def _scatter(self, n: ti.i32):
        for i in range(n):
            c = self.particle_cell[i]
            self.sorted_id[self.cell_start[c] + self.particle_rank[i]] = i

    # ------------------------------------------------------------------ helpers for other kernels
    @ti.func
    def cell_coord(self, x):
        c = ti.cast(ti.floor((x - self.origin) * self.inv_cell), ti.i32)
        return ti.max(ti.min(c, self.dims - 1), 0)

    @ti.func
    def valid(self, c) -> ti.i32:
        return (c[0] >= 0) & (c[1] >= 0) & (c[2] >= 0) & \
               (c[0] < self.dims[0]) & (c[1] < self.dims[1]) & (c[2] < self.dims[2])

    @ti.func
    def cell_index(self, c) -> ti.i32:
        return c[0] + self.dims[0] * (c[1] + self.dims[1] * c[2])

    def memory_mb(self) -> float:
        return (4 * (self.n_cells + 1) + 3 * 4 * self.capacity) / 1e6

