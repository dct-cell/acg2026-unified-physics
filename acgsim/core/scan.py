"""Parallel exclusive prefix sum (scan) of an i32 field, in one kernel launch.

Taichi has no portable scan primitive on Metal, so we implement a blocked scan:

    up:    split the array into chunks of CHUNK elements. One GPU thread scans one chunk
           serially (exclusive) and writes the chunk total into the next level's array,
           which is scanned the same way, until a single chunk remains.
    down:  from the coarsest level back to the data, every element adds the scanned total
           of the chunks before it.

Work is O(n) and there are log_CHUNK(n) levels (3 for ~16M elements). The levels are unrolled
with ti.static: top-level loops of a kernel run one after another, so one launch does it all.
"""

import taichi as ti

CHUNK = 256


@ti.data_oriented
class ExclusiveScan:
    def __init__(self, data):
        """data: the i32 field that run() scans in place."""
        self.levels = []  # (array, field receiving its chunk totals)
        arr = data
        while True:
            sums = ti.field(ti.i32, shape=(arr.shape[0] + CHUNK - 1) // CHUNK)
            self.levels.append((arr, sums))
            if sums.shape[0] == 1:
                break
            arr = sums

    @ti.kernel
    def run(self):
        for lv in ti.static(range(len(self.levels))):
            arr, sums = ti.static(self.levels[lv])
            for b in range(sums.shape[0]):
                acc = 0
                for t in range(b * CHUNK, ti.min((b + 1) * CHUNK, arr.shape[0])):
                    value = arr[t]
                    arr[t] = acc
                    acc += value
                sums[b] = acc
        for lv in ti.static(range(len(self.levels) - 2, -1, -1)):
            arr, sums = ti.static(self.levels[lv])
            for t in range(arr.shape[0]):
                arr[t] += sums[t // CHUNK]
