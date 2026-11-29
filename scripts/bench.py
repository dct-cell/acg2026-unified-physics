"""Acceleration benchmarks (results feed the report).

    python scripts/bench.py neighbours     # O(N^2) all-pairs vs counting-sort grid, GPU
    python scripts/bench.py backends       # dam-break frame time: CPU 1 thread / CPU all cores / GPU
    python scripts/bench.py stages         # per-stage GPU time of the backyard scene
    python scripts/bench.py plot           # figures from bench/results/*.json

Every measurement runs in a fresh process (Taichi is initialised once per process).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench/results"
FIGS = ROOT / "bench/figs"
sys.path.insert(0, str(ROOT))


# ----------------------------------------------------------------------------- workers
def worker_neighbours(arch: str, n: int, method: str) -> dict:
    """Count the neighbours of n random particles at liquid density, brute force or with the grid."""
    import numpy as np
    import taichi as ti

    from acgsim import ti_setup

    ti_setup.init(arch)
    from acgsim.core.grid import NeighborGrid

    r = 0.005
    h = 4 * r
    side = (n * (2 * r) ** 3) ** (1 / 3)  # cube that holds n particles at rest spacing 2r
    pts = np.random.default_rng(0).uniform(0, side, (n, 3)).astype(np.float32)
    pos = ti.Vector.field(3, ti.f32, shape=n)
    pos.from_numpy(pts)
    count = ti.field(ti.i32, shape=n)
    grid = NeighborGrid(n, (0, 0, 0), (side,) * 3, h)

    @ti.kernel
    def brute():
        for i in range(n):
            c = 0
            for j in range(n):
                if (pos[i] - pos[j]).norm_sqr() < h * h:
                    c += 1
            count[i] = c

    @ti.kernel
    def query():
        for i in range(n):
            xi = pos[i]
            cell = grid.cell_coord(xi)
            c = 0
            for off in ti.static(ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2)))):
                cc = cell + off
                if grid.valid(cc):
                    cid = grid.cell_index(cc)
                    for k in range(grid.cell_start[cid], grid.cell_start[cid + 1]):
                        if (xi - pos[grid.sorted_id[k]]).norm_sqr() < h * h:
                            c += 1
            count[i] = c

    def run():
        if method == "brute":
            brute()
        else:
            grid.build(pos, n)
            query()

    run()
    ti.sync()
    reps = 3 if method == "brute" else 20
    t0 = time.perf_counter()
    for _ in range(reps):
        run()
    ti.sync()
    ms = (time.perf_counter() - t0) / reps * 1e3
    return {"n": n, "method": method, "arch": arch, "ms": ms, "mean_neighbours": float(count.to_numpy().mean())}


def worker_frame(arch: str, threads: int, scene: str, radius: float, frames: int, stages: bool,
                 skip: int = 3) -> dict:
    """Average simulated-frame time of a scene after `skip` warm-up frames (optionally per solver stage)."""
    import taichi as ti

    from acgsim import ti_setup

    ti_setup.init(arch, cpu_threads=threads)
    sys.path.insert(0, str(ROOT))
    from acgsim.world import World
    from scripts.sim import load_scene_module

    world = World(load_scene_module(str(ROOT / "scenes" / f"{scene}.py")).build(radius=radius))
    for _ in range(skip):
        world.step_frame()
    ti.sync()
    if stages:
        world.timings = {}
    t0 = time.perf_counter()
    for _ in range(frames):
        world.step_frame()
    ti.sync()
    out = {"arch": arch, "threads": threads, "scene": scene, "radius": radius, "particles": world.n,
           "ms_per_frame": (time.perf_counter() - t0) / frames * 1e3, "substeps": world.params.substeps}
    if stages:
        out["stages_ms_per_frame"] = {k: v / frames * 1e3 for k, v in world.timings.items()}
    return out


# ----------------------------------------------------------------------------- driver
def spawn(args: list) -> dict:
    cmd = [sys.executable, __file__, "_worker", json.dumps(args)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("{")]
    if res.returncode != 0 or not lines:
        raise RuntimeError(res.stderr[-2000:])
    return json.loads(lines[-1])


def save(name, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(rows, indent=1))
    print(f"-> {RESULTS / f'{name}.json'}")


def bench_neighbours():
    rows = []
    for n in [4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 256_000, 512_000, 1_000_000]:
        for method in ["grid", "brute"]:
            if method == "brute" and n > 128_000:
                continue
            row = spawn(["neighbours", "gpu", n, method])
            rows.append(row)
            print(f"N={n:8d} {method:5s} {row['ms']:10.2f} ms  (neighbours {row['mean_neighbours']:.1f})")
    save("neighbours", rows)


def bench_backends():
    rows = []
    configs = [("gpu", 0), ("cpu", 0), ("cpu", 1)]
    for radius in [0.012, 0.009, 0.006, 0.0045]:
        for arch, threads in configs:
            frames = 2 if (arch == "cpu" and threads == 1 and radius < 0.006) else 5
            row = spawn(["frame", arch, threads, "dam_break", radius, frames, False])
            rows.append(row)
            print(f"r={radius:.4f} N={row['particles']:7d} {arch}/{threads or 'all'}: {row['ms_per_frame']:9.1f} ms/frame")
    save("backends", rows)


def bench_stages():
    # time the hammock while it is full of water and ducks (frames 330-360)
    row = spawn(["frame", "gpu", 0, "backyard", 0.0045, 30, True, 330])
    print(json.dumps(row, indent=1))
    save("stages_backyard", [row])


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"grid": "#2a6f97", "brute": "#c44536", "gpu": "#2a6f97", "cpu-all": "#e09f3e", "cpu-1": "#9e2a2b"}

    nb = json.loads((RESULTS / "neighbours.json").read_text())
    fig, ax = plt.subplots(figsize=(3.3, 2.3), dpi=300)
    for method, label in [("brute", "all pairs $O(N^2)$"), ("grid", "counting-sort grid $O(N)$")]:
        rs = [r for r in nb if r["method"] == method]
        ax.loglog([r["n"] for r in rs], [r["ms"] for r in rs], "o-", ms=3, lw=1.2, color=colors[method], label=label)
    ax.set_xlabel("particles")
    ax.set_ylabel("neighbour search (ms)")
    ax.legend(frameon=False)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGS / "neighbours.pdf")
    fig.savefig(FIGS / "neighbours.png")

    be = json.loads((RESULTS / "backends.json").read_text())
    fig, ax = plt.subplots(figsize=(3.3, 2.3), dpi=300)
    for arch, threads, key, label in [("cpu", 1, "cpu-1", "CPU, 1 thread"), ("cpu", 0, "cpu-all", "CPU, 14 threads"),
                                      ("gpu", 0, "gpu", "GPU (Metal, M4 Pro)")]:
        rs = sorted([r for r in be if r["arch"] == arch and r["threads"] == threads], key=lambda r: r["particles"])
        ax.loglog([r["particles"] for r in rs], [r["ms_per_frame"] for r in rs], "o-", ms=3, lw=1.2,
                  color=colors[key], label=label)
    ax.set_xlabel("particles")
    ax.set_ylabel("time per frame (ms)")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGS / "backends.pdf")
    fig.savefig(FIGS / "backends.png")
    print(f"-> {FIGS}")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "_worker":
        a = json.loads(sys.argv[2])
        if a[0] == "neighbours":
            print(json.dumps(worker_neighbours(*a[1:])))
        else:
            print(json.dumps(worker_frame(*a[1:])))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["neighbours", "backends", "stages", "plot", "all"])
    what = ap.parse_args().what
    if what in ("neighbours", "all"):
        bench_neighbours()
    if what in ("backends", "all"):
        bench_backends()
    if what in ("stages", "all"):
        bench_stages()
    if what in ("plot", "all"):
        plot()


if __name__ == "__main__":
    main()
