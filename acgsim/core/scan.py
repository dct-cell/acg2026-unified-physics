"""Parallel exclusive prefix sum (scan) for i32 fields.

Taichi has no portable scan primitive on Metal, so we implement a blocked scan:

    level 0:  split the array into chunks of CHUNK elements. One GPU thread scans one
              chunk serially (exclusive) and writes the chunk total into `sums`.
    level 1+: `sums` is scanned recursively with the same procedure.
    finally:  every element adds the scanned total of the chunks before it.

Work is O(n) and the recursion depth is log_CHUNK(n) (3 levels for ~16M elements).
"""


import taichi as ti

CHUNK = 256


@ti.data_oriented
class ExclusiveScan:
    def __init__(self, n: int):
        self.n = n
        self.levels = []  # (input size, field holding the chunk totals of that input)
        size = n
        while True:
            n_chunks = (size + CHUNK - 1) // CHUNK
            self.levels.append((size, ti.field(ti.i32, shape=n_chunks)))
            if n_chunks == 1:
                break
            size = n_chunks

    def run(self, data) -> None:
        """In-place exclusive scan of data[0:n]."""
        self._scan(data, 0)

    def _scan(self, arr, level: int) -> None:
        size, sums = self.levels[level]
        self._chunk_scan(arr, sums, size)
        if sums.shape[0] > 1:
            self._scan(sums, level + 1)
            self._add_chunk_offsets(arr, sums, size)

    @ti.kernel
    def _chunk_scan(self, arr: ti.template(), sums: ti.template(), size: ti.i32):
        n_chunks = (size + CHUNK - 1) // CHUNK
        for b in range(n_chunks):
            acc = 0
            end = ti.min((b + 1) * CHUNK, size)
            for t in range(b * CHUNK, end):
                value = arr[t]
                arr[t] = acc
                acc += value
            sums[b] = acc

    @ti.kernel
    def _add_chunk_offsets(self, arr: ti.template(), sums: ti.template(), size: ti.i32):
        for t in range(size):
            arr[t] += sums[t // CHUNK]
