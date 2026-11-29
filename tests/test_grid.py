"""Correctness checks for the GPU prefix scan and the hashed neighbour grid.

Run:  .venv/bin/python tests/test_grid.py [arch]
"""

import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim import ti_setup  # noqa: E402

ti_setup.init(sys.argv[1] if len(sys.argv) > 1 else "gpu")

from acgsim.core.grid import P1, P2, P3, NeighborGrid  # noqa: E402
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


def bucket_reference(c: np.ndarray, n_buckets: int) -> np.ndarray:
    """NumPy version of NeighborGrid.bucket (uint32 arithmetic wraps like the GPU's)."""
    q = (c.astype(np.int64) >> 2).astype(np.uint32)
    with np.errstate(over="ignore"):
        h = q[:, 0] * np.uint32(P1) + q[:, 1] * np.uint32(P2) + q[:, 2] * np.uint32(P3)
        h ^= h >> np.uint32(16)
        h *= np.uint32(0x7FEB352D)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x846CA68B)
        h ^= h >> np.uint32(16)
    local = ((c[:, 0] & 3) | ((c[:, 1] & 3) << 2) | ((c[:, 2] & 3) << 4)).astype(np.uint32)
    return ((h << np.uint32(6)) | local) & np.uint32(n_buckets - 1)


def test_hash():
    m = 100_000
    cells = np.random.default_rng(2).integers(-2 ** 30, 2 ** 30, size=(m, 3)).astype(np.int32)
    grid = NeighborGrid(1000, 0.1)
    cf = ti.Vector.field(3, ti.i32, shape=m)
    out = ti.field(ti.i32, shape=m)
    cf.from_numpy(cells)

    @ti.kernel
    def evaluate():
        for i in range(m):
            out[i] = grid.bucket(cf[i])

    evaluate()
    assert np.array_equal(out.to_numpy(), bucket_reference(cells, grid.n_buckets).astype(np.int32)), "bucket()"
    print("hash ok")


def test_grid():
    """Clusters far apart and at negative coordinates, points on cell corners, 10% inactive particles,
    queries from moved positions, and a table of only 64 buckets (one 4x4x4 block: every block collides,
    so queries see many foreign particles that their distance test must reject) vs the default size."""
    rng = np.random.default_rng(1)
    h = 0.05
    centres = [(-37.31, 12.07, -80.6), (0.0, 0.0, 0.0), (1000.4, -2000.2, 3.3)]
    pts = np.concatenate([np.asarray(c) + 1.5 * h * rng.standard_normal((4000, 3)) for c in centres]
                         + [h * rng.integers(-3, 4, size=(300, 3))]).astype(np.float32)
    n = len(pts)
    active = (rng.uniform(size=n) > 0.1).astype(np.int32)
    moved = (pts + rng.uniform(-0.3 * h, 0.3 * h, pts.shape)).astype(np.float32)

    # brute force with the same float32 cells as the GPU; pairs within 1e-5 of h may go either way
    inv = np.float32(1.0 / h)
    built, query = np.floor(pts * inv).astype(np.int64), np.floor(moved * inv).astype(np.int64)
    sample = rng.choice(n, size=600, replace=False)
    near = (np.abs(built[None, :, :] - query[sample, None, :]) <= 1).all(-1) & (active[None, :] == 1)
    d2 = ((moved[sample, None, :].astype(np.float64) - moved[None, :, :]) ** 2).sum(-1)
    low = (near & (d2 < h * h * (1 - 1e-5))).sum(1)
    high = (near & (d2 < h * h * (1 + 1e-5))).sum(1)

    pos = ti.Vector.field(3, ti.f32, shape=n)
    cur = ti.Vector.field(3, ti.f32, shape=n)
    act = ti.field(ti.i32, shape=n)
    counts = ti.field(ti.i32, shape=n)
    pos.from_numpy(pts)
    cur.from_numpy(moved)
    act.from_numpy(active)

    for n_buckets in (64, 0):
        grid = NeighborGrid(n, h, n_buckets=n_buckets)
        grid.build(pos, n, act)

        @ti.kernel
        def count_neighbours():
            for i in range(n):
                xi = cur[i]
                c = grid.cell_coord(xi)
                m = 0
                for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                    cc = c + off
                    bk = grid.bucket(cc)
                    for k in range(grid.bucket_start[bk], grid.bucket_start[bk + 1]):
                        if (xi - cur[grid.sorted_id[k]]).norm_sqr() < h * h:
                            m += 1
                counts[i] = m

        count_neighbours()
        got = counts.to_numpy()[sample]
        sid = grid.sorted_id.to_numpy()
        start = grid.bucket_start.to_numpy()
        assert np.array_equal(np.sort(sid), np.arange(n)), "sorted_id is not a permutation"
        assert start[grid.n_buckets] == active.sum(), "sentinel bucket must start after the active particles"
        assert np.array_equal(np.sort(sid[active.sum():]), np.nonzero(active == 0)[0]), "inactive tail"
        assert np.all(low <= got) and np.all(got <= high), "neighbour counts differ from brute force"
        print(f"grid ok ({grid.n_buckets} buckets, max bucket {np.diff(start)[:grid.n_buckets].max()}, "
              f"mean neighbours {got.mean():.1f})")


if __name__ == "__main__":
    test_scan()
    test_hash()
    test_grid()
