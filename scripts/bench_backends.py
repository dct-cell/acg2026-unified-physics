"""The benchmarks of December 22, 2026, run alike on a Mac (Metal) and a server (CUDA, one A100).

The published numbers (bench/results/2026-12-22/) were measured on the solver of v1.1; its physics code is unchanged
since. Every configuration runs in a fresh process, single precision, without rendering or file export, on one GPU,
with ti.sync() before and after the timed frames.

  A  neighbour search   same random points (1 per cm^3, radius h = 2 cm, ~33 neighbours each),
                        brute force against the hash grid (build included), 4k to 128k points;
                        the grid alone up to 1M. 3 warm-up calls, 5 batches of 10, median.
                        Per-particle neighbour counts of both methods must match.
  B  CPU against GPU    fluid-only dam break (1.2 x 0.6 m tank, 0.4 x 0.6 x 0.6 m column), 60 Hz,
                        6 substeps x 3 iterations. Radius 12, 9, 6, 4.5, 3 and 2 mm: 10k to 2.2M
                        particles. GPU, all CPU threads, one CPU thread (not at 2 mm: ~25-35 min
                        alone). 5 warm-up frames, 5 batches of 3 frames, median.
  C  backyard           water, hammock and three ducks, 4.5 mm (~42k particles), 16 substeps x 2
                        iterations. 330 frames first (5.5 s: water in the hammock, ducks in the
                        water, the corner still pinned), then 5 batches of 3 frames, median, on the
                        GPU, all CPU threads and one CPU thread; and once on the GPU with a sync
                        after every solver stage, for the share of each stage (not for the total).

    .venv/bin/python -B scripts/bench_backends.py OUTDIR            everything (Mac about 45 min, the server about 1 h)
    .venv/bin/python -B scripts/bench_backends.py OUTDIR --parts B  only some parts (A, B, C)
    .venv/bin/python -B scripts/bench_backends.py OUTDIR --quick    a two-minute trial of the script itself
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BATCHES, WARMUP, FRAMES, PREROLL = 5, 5, 3, 330


def milliseconds(fn, count):
    import taichi as ti
    ti.sync()
    start = time.perf_counter_ns()
    for _ in range(count):
        fn()
    ti.sync()
    return (time.perf_counter_ns() - start) / count / 1e6


def measure(task):
    from acgsim import ti_setup
    import numpy as np
    import taichi as ti
    arch, kind = task["arch"], task["kind"]
    ti_setup.init(arch, cpu_threads=task.get("threads", 0), precision="f32")
    actual = ti.lang.impl.current_cfg().arch.name
    if arch != "cpu" and actual != arch:
        raise RuntimeError(f"Expected {arch}, Taichi selected {actual}. Stopping before recording a fallback.")
    if arch == "cpu" and actual not in ("arm64", "x64", "cpu"):
        raise RuntimeError("Unexpected CPU backend: "+actual)
    result = {**task, "backend":actual}
    if kind=="neighbours":
        from acgsim.core.grid import NeighborGrid
        n, h = task["n"], 0.02
        side = (n * .01**3)**(1/3)
        pts = np.random.default_rng(0).uniform(0, side, (n,3)).astype(np.float32)
        pos = ti.Vector.field(3,ti.f32, shape=n)
        pos.from_numpy(pts)
        count=ti.field(ti.i32,shape=n)
        grid=NeighborGrid(n,h)

        @ti.kernel
        def brute():
            for i in range(n):
                c=0
                for j in range(n):
                    if (pos[i]-pos[j]).norm_sqr()<h*h:
                        c+=1
                count[i]=c

        @ti.kernel
        def query():
            for i in range(n):
                xi=pos[i]
                cell=grid.cell_coord(xi)
                c=0
                for off in ti.static(ti.grouped(ti.ndrange((-1,2),(-1,2),(-1,2)))):
                    bk=grid.bucket(cell+off)
                    for k in range(grid.bucket_start[bk],grid.bucket_start[bk+1]):
                        if (xi-pos[grid.sorted_id[k]]).norm_sqr()<h*h:
                            c+=1
                count[i]=c

        def hashed():
            grid.build(pos,n)
            query()

        methods=[("grid",hashed)]
        if n<=128000:
            methods.append(("brute",brute))
        ref=None
        samples={name:[] for name,_ in methods}
        for name,fn in methods:
            for _ in range(3):
                fn()
            ti.sync()
            counts=count.to_numpy()
            if ref is not None and not np.array_equal(ref,counts):
                raise RuntimeError(f"Neighbour count mismatch at N={n}: {(ref!=counts).sum()}")
            ref=counts
        for batch in range(BATCHES):
            for name,fn in (methods[::-1] if batch%2 else methods):
                samples[name].append(milliseconds(fn,10))
        return [dict(**result,method=name,ms=statistics.median(values),batches_ms=values,
                     iterations_per_batch=10,warmup_iterations=3,mean_neighbours=float(ref.mean()),
                     matched_brute=(True if len(methods)==2 else None)) for name,values in samples.items()]
    from acgsim.world import World
    from scripts.sim import load_scene_module
    stage=kind=="stages_backyard"
    scene="backyard" if stage else "dam_break"
    world=World(load_scene_module(str(ROOT/"scenes"/(scene+".py"))).build(radius=task["radius"]))
    skip=330 if stage else WARMUP
    for _ in range(skip):
        world.step_frame()
    ti.sync()
    result.update(scene=scene,particles=world.n,substeps=world.params.substeps,iterations=world.params.iterations,
                  warmup_frames=skip,fps=world.params.fps)
    if stage:
        world.timings={}
        total=milliseconds(world.step_frame,30)
        result.update(frames=30,ms_per_frame=total,particles_end=world.n,
                      stages_ms_per_frame={k:v*1000/30 for k,v in world.timings.items()})
    else:
        samples=[milliseconds(world.step_frame, FRAMES) for _ in range(BATCHES)]
        result.update(frames=FRAMES*BATCHES,frames_per_batch=FRAMES,batches_ms=samples,
                      ms_per_frame=statistics.median(samples),mean_ms_per_frame=statistics.mean(samples))
    if not np.isfinite(world.x.to_numpy()[:world.n]).all():
        raise RuntimeError("Non-finite positions")
    return [result]


def gpu_arch():
    return "metal" if sys.platform == "darwin" else "cuda"


def cpu_quota():
    """CPUs' worth of time a container may use (cgroup v2 cpu.max or v1 cfs quota), None if unlimited.
    The server's container sees 128 CPUs but may use 75: more threads than that are throttled."""
    v2 = Path("/sys/fs/cgroup/cpu.max")
    if v2.is_file():
        a, b = v2.read_text().split()
        return None if a == "max" else int(a) / int(b)
    for folder in ("/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"):
        q, p = Path(folder, "cpu.cfs_quota_us"), Path(folder, "cpu.cfs_period_us")
        if q.is_file() and p.is_file():
            a, b = int(q.read_text()), int(p.read_text())
            return None if a <= 0 else a / b
    return None


def cpu_threads():
    """Threads this process may use: the affinity mask, capped by the container's CPU quota."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = cpu_quota()
    return n if quota is None else min(n, max(1, int(quota)))


def backyard(task):
    """Part C on one backend: the frame time of the whole three-material solver."""
    import numpy as np
    import taichi as ti
    from acgsim.world import World
    from scenes import backyard as scene
    world = World(scene.build(radius=task["radius"]))
    if world.timings is not None:
        raise RuntimeError("stage timers are on")
    start = time.perf_counter()
    for _ in range(task["preroll"]):
        world.step_frame()
    ti.sync()
    preroll_s = time.perf_counter() - start
    n0 = int(world.n)
    batches = [milliseconds(world.step_frame, FRAMES) for _ in range(BATCHES)]
    if not np.isfinite(world.x.to_numpy()[: world.n]).all():
        raise RuntimeError("non-finite positions")
    return [dict(scene="backyard", particles=n0, particles_end=int(world.n), substeps=world.params.substeps,
                 iterations=world.params.iterations, fps=world.params.fps, warmup_frames=task["preroll"],
                 frames=BATCHES * FRAMES, frames_per_batch=FRAMES, batches_ms=batches,
                 ms_per_frame=statistics.median(batches), mean_ms_per_frame=statistics.mean(batches),
                 preroll_seconds=round(preroll_s, 1))]


def worker(task):
    if task["kind"] != "backyard":
        return measure(task)
    import taichi as ti
    from acgsim import ti_setup
    ti_setup.init(task["arch"], cpu_threads=task.get("threads", 0), precision="f32")
    actual = ti.lang.impl.current_cfg().arch.name
    if (task["arch"] == "cpu") != (actual in ("arm64", "x64")) or (task["arch"] != "cpu" and actual != task["arch"]):
        raise RuntimeError(f"expected {task['arch']}, Taichi selected {actual}")
    return [dict(task, backend=actual, **row) for row in backyard(task)]


def info(cmd):
    try:
        return subprocess.check_output(cmd, timeout=12, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--parts", default="ABC")
    ap.add_argument("--rest", type=float, default=10.0, help="seconds of rest before each configuration")
    ap.add_argument("--quick", action="store_true", help="tiny sizes: a trial of the script, not a measurement")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        print("RESULT: " + json.dumps(worker(json.loads(args.worker))), flush=True)
        return

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    gpu, threads = gpu_arch(), cpu_threads()
    if gpu == "cuda":
        first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = first  # one GPU, also for the workers
        device = info(["nvidia-smi", "-i", first, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
        cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")), "")
    else:
        device = cpu = info(["sysctl", "-n", "machdep.cpu.brand_string"])
    commit = info(["git", "-C", str(ROOT), "describe", "--always", "--dirty"])
    meta = dict(commit=commit, utc=datetime.now(timezone.utc).isoformat(), backend=gpu, gpu=device, cpu=cpu,
                threads=threads, logical_cpus=os.cpu_count(), cpu_quota=cpu_quota(),
                load_average=os.getloadavg(), python=platform.python_version(), platform=platform.platform(),
                precision="f32", batches=BATCHES, frames_per_batch=FRAMES, quick=args.quick,
                deps={p: importlib.metadata.version(p) for p in ("taichi", "numpy")},
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps(meta, indent=1), flush=True)
    (out / "environment.json").write_text(json.dumps(meta, indent=1) + "\n")

    tasks = []
    if "A" in args.parts:
        sizes = (4000, 8000) if args.quick else (4000, 8000, 16000, 32000, 64000, 128000, 256000, 512000, 1000000)
        tasks += [("A_neighbours", dict(kind="neighbours", arch=gpu, n=n)) for n in sizes]
    if "B" in args.parts:
        for r in ((0.012,) if args.quick else (0.012, 0.009, 0.006, 0.0045, 0.003, 0.002)):
            for arch, t in ((gpu, 0), ("cpu", threads), ("cpu", 1)):
                if not (r < 0.0025 and t == 1):
                    tasks.append(("B_backends", dict(kind="backends", arch=arch, radius=r, threads=t)))
    if "C" in args.parts:
        r, pre = (0.009, 10) if args.quick else (0.0045, PREROLL)
        tasks += [("C_backyard", dict(kind="backyard", arch=a, threads=t, radius=r, preroll=pre))
                  for a, t in ((gpu, 0), ("cpu", threads), ("cpu", 1))]
        if not args.quick:
            tasks.append(("C_stages", dict(kind="stages_backyard", arch=gpu, radius=0.0045)))

    results = {}
    for k, (part, task) in enumerate(tasks, 1):
        if args.rest and not args.quick:
            time.sleep(args.rest)
        load = os.getloadavg()[0]
        print(f"[{k}/{len(tasks)}] {part} {task}  (load {load:.1f})", flush=True)
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(out), "--worker", json.dumps(task)],
                             stdout=subprocess.PIPE, text=True, check=True)
        rows = json.loads(next(l[8:] for l in res.stdout.splitlines() if l.startswith("RESULT: ")))
        for row in rows:
            row.update(load_before=round(load, 2), seconds=round(time.perf_counter() - t0, 1))
            ms = row.get("ms_per_frame", row.get("ms"))
            spread = row.get("batches_ms") or []
            print(f"     {row.get('method', row['arch'])} {row.get('threads', '') or ''} "
                  f"{row.get('particles', row.get('n')):,} -> {ms:.3f} ms"
                  + (f"  (batches {min(spread):.2f} to {max(spread):.2f})" if spread else ""), flush=True)
        results.setdefault(part, []).extend(rows)
        (out / f"{part}.json").write_text(json.dumps(results[part], indent=1) + "\n")
    (out / "COMPLETE").write_text(meta["commit"] + "\n")
    print("COMPLETE", out, flush=True)


if __name__ == "__main__":
    main()
