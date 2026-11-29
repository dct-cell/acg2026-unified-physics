"""Acceleration benchmarks (results feed the report).

    python scripts/bench.py all                # everything below, then the figures
    python scripts/bench.py neighbours         # O(N^2) all-pairs vs hashed grid, GPU
    python scripts/bench.py backends           # dam-break frame time: CPU 1 thread / all threads / GPU
    python scripts/bench.py stages             # per-stage GPU time of the backyard scene
    python scripts/bench.py plot               # figures from the saved results

Results go to bench/results/<tag>/ and figures to bench/figs/<tag>/, one directory per machine
(--tag; the default is derived from the GPU name, e.g. apple-m4-pro or nvidia-a100-sxm4-80gb).
Every measurement runs in a fresh process (Taichi is initialised once per process).
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def device_name() -> str:
    """GPU of this machine (nvidia-smi, or the Apple chip name), for labels and the default tag."""
    for cmd in (["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                ["sysctl", "-n", "machdep.cpu.brand_string"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            continue
        if out:
            return out
    return platform.machine()


def backend() -> str:
    import taichi as ti

    return ti.lang.impl.current_cfg().arch.name  # metal, cuda, arm64, x64, ...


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
    grid = NeighborGrid(n, h)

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
                bk = grid.bucket(cell + off)
                for k in range(grid.bucket_start[bk], grid.bucket_start[bk + 1]):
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
    return {"n": n, "method": method, "arch": arch, "backend": backend(), "ms": ms,
            "mean_neighbours": float(count.to_numpy().mean())}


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
    out = {"arch": arch, "threads": threads, "backend": backend(), "device": device_name(),
           "threads_used": threads or os.cpu_count(), "scene": scene, "radius": radius, "particles": world.n,
           "ms_per_frame": (time.perf_counter() - t0) / frames * 1e3, "substeps": world.params.substeps,
           "frames": frames, "warmup_frames": skip}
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


def save(tag, name, rows):
    out = ROOT / "bench/results" / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rows, indent=1))
    print(f"-> {out / f'{name}.json'}")


def load(tag, name):
    return json.loads((ROOT / "bench/results" / tag / f"{name}.json").read_text())


def bench_neighbours(tag):
    rows = []
    for n in [4_000, 8_000, 16_000, 32_000, 64_000, 128_000, 256_000, 512_000, 1_000_000]:
        for method in ["grid", "brute"]:
            if method == "brute" and n > 128_000:
                continue
            row = spawn(["neighbours", "gpu", n, method])
            rows.append(row)
            print(f"N={n:8d} {method:5s} {row['ms']:10.2f} ms  (neighbours {row['mean_neighbours']:.1f})")
    save(tag, "neighbours", rows)


def bench_backends(tag):
    rows = []
    configs = [("gpu", 0), ("cpu", 0), ("cpu", 1)]
    for radius in [0.012, 0.009, 0.006, 0.0045]:
        for arch, threads in configs:
            if arch == "gpu":  # millisecond frames: warm up past one-time costs and average more frames
                frames, skip = 30, 10
            else:
                frames, skip = (2 if threads == 1 and radius < 0.006 else 5), 3
            row = spawn(["frame", arch, threads, "dam_break", radius, frames, False, skip])
            rows.append(row)
            print(f"r={radius:.4f} N={row['particles']:7d} {arch}/{threads or 'all'}: {row['ms_per_frame']:9.1f} ms/frame")
    save(tag, "backends", rows)


def bench_stages(tag):
    # time the hammock while it is full of water and ducks (frames 330-360)
    row = spawn(["frame", "gpu", 0, "backyard", 0.0045, 30, True, 330])
    print(json.dumps(row, indent=1))
    save(tag, "stages_backyard", [row])


def plot(tag):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = ROOT / "bench/figs" / tag
    figs.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"grid": "#2a6f97", "brute": "#c44536", "gpu": "#2a6f97", "cpu-all": "#e09f3e", "cpu-1": "#9e2a2b"}

    nb = load(tag, "neighbours")
    fig, ax = plt.subplots(figsize=(3.3, 2.3), dpi=300)
    for method, label in [("brute", "all pairs $O(N^2)$"), ("grid", "hashed grid $O(N)$")]:
        rs = [r for r in nb if r["method"] == method]
        ax.loglog([r["n"] for r in rs], [r["ms"] for r in rs], "o-", ms=3, lw=1.2, color=colors[method], label=label)
    ax.set_xlabel("particles")
    ax.set_ylabel("neighbour search (ms)")
    ax.legend(frameon=False)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(figs / "neighbours.pdf")
    fig.savefig(figs / "neighbours.png")

    be = load(tag, "backends")
    fig, ax = plt.subplots(figsize=(3.3, 2.3), dpi=300)
    for arch, threads, key in [("cpu", 1, "cpu-1"), ("cpu", 0, "cpu-all"), ("gpu", 0, "gpu")]:
        rs = sorted([r for r in be if r["arch"] == arch and r["threads"] == threads], key=lambda r: r["particles"])
        n = rs[0]["threads_used"]
        label = f"GPU ({rs[0]['backend']}, {rs[0]['device']})" if arch == "gpu" else f"CPU, {n} thread" + "s" * (n > 1)
        ax.loglog([r["particles"] for r in rs], [r["ms_per_frame"] for r in rs], "o-", ms=3, lw=1.2,
                  color=colors[key], label=label)
    ax.set_xlabel("particles")
    ax.set_ylabel("time per frame (ms)")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(figs / "backends.pdf")
    fig.savefig(figs / "backends.png")
    print(f"-> {figs}")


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
    ap.add_argument("--tag", default=None, help="results directory (default: derived from the GPU name)")
    args = ap.parse_args()
    tag = args.tag or re.sub(r"[^a-z0-9]+", "-", device_name().lower()).strip("-")
    if args.what in ("neighbours", "all"):
        bench_neighbours(tag)
    if args.what in ("backends", "all"):
        bench_backends(tag)
    if args.what in ("stages", "all"):
        bench_stages(tag)
    if args.what in ("plot", "all"):
        plot(tag)


if __name__ == "__main__":
    main()
