"""Neighbour search on a hashed uniform grid, rebuilt every substep by a GPU counting sort.

Cells have the size of the interaction radius h, so the neighbours of a particle lie in the 3x3x3
cells around it. Cells are not stored densely: cell c = floor(x / h) is mapped to one of T buckets
(spatial hashing, Teschner et al. 2003), so memory and build time follow the number of particles,
not the extent of the scene.

    bucket(c) = (H(c >> 2) << 6 | c & 3) mod T,     H(q) = mix(q.x p1 + q.y p2 + q.z p3)   (u32, wraps)

Each 4x4x4 block of cells gets 64 consecutive buckets, so cells close in space stay close in memory.
The primes are Teschner's, but summed and passed through an integer finaliser (lowbias32) instead of
XOR-ed: with XOR, (x, y, z) and (-x, -y, z) always collide (-a == a ^ 0xFFFFFFFE for odd a), which
symmetric scenes hit constantly.

Why queries need no "is this my cell?" check (it would cost a 12-byte read per candidate):
  * the 27 cells around a particle differ in their low two bits (c & 3) along some axis, so they
    fall into 27 different buckets and no particle is visited twice;
  * a bucket may also hold another cell, but that cell agrees with the queried one modulo 4 on every
    axis, so it is at least 3 cells (more than 2h) away from the querying particle, and every query
    rejects it with its own distance test (r < h).
(Like any cell list, this assumes particles move much less than h between build and query.)

build() is a counting sort over buckets:

    1. bin      clear the counts; every particle atomically increments its bucket, and the value
                returned by the atomic add is its rank inside the bucket (inactive particles go to a
                sentinel bucket T that no query visits)
    2. scan     exclusive prefix sum of the counts -> first sorted slot of every bucket
    3. scatter  sorted_id[bucket_start[b] + rank] = particle

Neighbour loop used by the physics kernels:

    c = g.cell_coord(x_i)
    for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
        bk = g.bucket(c + off)
        for k in range(g.bucket_start[bk], g.bucket_start[bk + 1]):
            ...   # particle g.sorted_id[k]; reject it if farther than h
"""

import taichi as ti

from .scan import ExclusiveScan

P1, P2, P3 = 73856093, 19349663, 83492791  # Teschner et al. 2003


def _given(field) -> bool:  # "is not" is not allowed inside ti.static, a call is
    return field is not None


@ti.data_oriented
class NeighborGrid:
    def __init__(self, capacity: int, cell_size: float, n_buckets: int = 0):
        self.capacity = int(capacity)
        self.inv_cell = 1.0 / float(cell_size)
        self.n_buckets = n_buckets or max(64, 1 << (2 * self.capacity - 1).bit_length())  # >= 2 x capacity
        if self.n_buckets < 64 or self.n_buckets & (self.n_buckets - 1):
            raise ValueError("n_buckets must be a power of two >= 64 (one 4x4x4 block)")
        self.bucket_start = ti.field(ti.i32, shape=self.n_buckets + 1)  # [T]: sentinel bucket
        self.bucket_of = ti.field(ti.i32, shape=self.capacity)
        self.rank = ti.field(ti.i32, shape=self.capacity)
        self.sorted_id = ti.field(ti.i32, shape=self.capacity)
        self.scan = ExclusiveScan(self.n_buckets + 1)

    # ------------------------------------------------------------------ host API
    def build(self, pos, n: int, active=None) -> None:
        """Sort particles 0..n-1 of the vec3 field `pos` into buckets (active == 0: not found by queries)."""
        self._bin(pos, active, int(n))
        self.scan.run(self.bucket_start)
        self._scatter(int(n))

    @ti.kernel
    def gather(self, src: ti.template(), dst: ti.template(), n: ti.i32):
        """dst[k] = src[sorted_id[k]]: copy per-particle data into sorted order."""
        for k in range(n):
            dst[k] = src[self.sorted_id[k]]

    def memory_mb(self) -> float:
        return (4 * (self.n_buckets + 1) + 12 * self.capacity) / 1e6

    # ------------------------------------------------------------------ kernels
    @ti.kernel
    def _bin(self, pos: ti.template(), active: ti.template(), n: ti.i32):
        for b in range(self.n_buckets + 1):
            self.bucket_start[b] = 0
        for i in range(n):
            b = self.bucket(self.cell_coord(pos[i]))
            if ti.static(_given(active)):
                if active[i] == 0:
                    b = self.n_buckets
            self.bucket_of[i] = b
            self.rank[i] = ti.atomic_add(self.bucket_start[b], 1)

    @ti.kernel
    def _scatter(self, n: ti.i32):
        for i in range(n):
            self.sorted_id[self.bucket_start[self.bucket_of[i]] + self.rank[i]] = i

    # ------------------------------------------------------------------ helpers for other kernels
    @ti.func
    def cell_coord(self, x):
        return ti.cast(ti.floor(x * self.inv_cell), ti.i32)

    @ti.func
    def bucket(self, c) -> ti.i32:
        q = ti.cast(c >> 2, ti.u32)  # the 4x4x4 block (arithmetic shift: floor division for c < 0)
        h = q[0] * ti.u32(P1) + q[1] * ti.u32(P2) + q[2] * ti.u32(P3)  # unsigned: wraps mod 2^32
        h ^= ti.bit_shr(h, 16)  # lowbias32 finaliser (logical shifts): all bits reach the low ones
        h *= ti.u32(0x7FEB352D)
        h ^= ti.bit_shr(h, 15)
        h *= ti.u32(0x846CA68B)
        h ^= ti.bit_shr(h, 16)
        local = ti.cast((c[0] & 3) | ((c[1] & 3) << 2) | ((c[2] & 3) << 4), ti.u32)
        return ti.cast(((h << 6) | local) & ti.u32(self.n_buckets - 1), ti.i32)
