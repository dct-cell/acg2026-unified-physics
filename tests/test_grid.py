"""Correctness checks for the GPU prefix scan and the counting-sort neighbour grid.

Run:  .venv/bin/python tests/test_grid.py [arch]
"""

import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")

from acgsim.core.grid import NeighborGrid  # noqa: E402
from acgsim.core.scan import ExclusiveScan  # noqa: E402


def test_scan():
    rng = np.random.default_rng(0)
    for n in [1, 7, 256, 257, 65_536, 1_000_003]:
        data = rng.integers(0, 9, size=n).astype(np.int32)
        f = ti.field(ti.i32, shape=n)
        f.from_numpy(data)
        ExclusiveScan(n).run(f)
        expect = np.concatenate([[0], np.cumsum(data)[:-1]]).astype(np.int32)
        assert np.array_equal(f.to_numpy(), expect), f"scan mismatch for n={n}"
    print("scan ok")


def test_grid():
    rng = np.random.default_rng(1)
    n, h = 20_000, 0.05
    pts = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
    pts[:2000] = 0.3 + 0.02 * rng.standard_normal((2000, 3))  # a dense blob
    pos = ti.Vector.field(3, ti.f32, shape=n)
    pos.from_numpy(pts)
    grid = NeighborGrid(n, (0, 0, 0), (1, 1, 1), h)
    grid.build(pos, n)

    counts = ti.field(ti.i32, shape=n)

    @ti.kernel
    def count_neighbors():
        for i in range(n):
            xi = pos[i]
            c = grid.cell_coord(xi)
            m = 0
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                cc = c + off
                if grid.valid(cc):
                    cid = grid.cell_index(cc)
                    for k in range(grid.cell_start[cid], grid.cell_start[cid + 1]):
                        j = grid.sorted_id[k]
                        if (xi - pos[j]).norm_sqr() < h * h:
                            m += 1
            counts[i] = m

    count_neighbors()
    got = counts.to_numpy()

    sid = grid.sorted_id.to_numpy()
    assert np.array_equal(np.sort(sid), np.arange(n)), "sorted_id is not a permutation"
    start = grid.cell_start.to_numpy()
    assert start[-1] == n and np.all(np.diff(start) >= 0)

    sample = rng.choice(n, size=500, replace=False)
    d2 = ((pts[sample, None, :] - pts[None, :, :]) ** 2).sum(-1)
    expect = (d2 < h * h).sum(1)
    assert np.array_equal(got[sample], expect), "neighbour counts differ from brute force"
    print(f"grid ok (dims {grid.dims_py}, mean neighbours {got.mean():.1f})")


if __name__ == "__main__":
    test_scan()
    test_grid()
