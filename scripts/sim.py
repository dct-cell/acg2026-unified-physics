"""Run a scene headless, optionally exporting frames and GGUI snapshots.

    python scripts/sim.py scenes/dam_break.py --frames 120 --out out/dam_break --snap 20
    python scripts/sim.py scenes/backyard.py --frames 0 --out out/backyard   # only refresh scene.json
    python scripts/sim.py scenes/balloon.py --frames 640 --out out/balloon --export 96:200:1,200:640:2
    python scripts/sim.py scenes/balloon.py --frames 640 --out out/balloon --export shots

Frames are written uncompressed on a background thread (acgsim/export.py); --export writes only
the frames a video uses (large runs are limited by disk space, not by simulation time): a frame
list, or "shots" for the frames of the scene's shot list (render settings "shots").

--frames 0 only rewrites scene.json, e.g. after the scene's render settings or shots were edited: with
the options of the run that made the frames (it refuses if anything but the render settings differs;
scene.json keeps the scene's build arguments and SimParams in effect, defaults included).
"""

import argparse
import importlib.util
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_scene_module(path: str):
    spec = importlib.util.spec_from_file_location("scene_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--out", type=str, default=None, help="export frames (npz) to this directory")
    ap.add_argument("--snap", type=int, default=0, help="save a GGUI snapshot every N frames")
    ap.add_argument("--arch", default="gpu")
    ap.add_argument("--precision", default="f32", choices=["f32", "f64"],
                    help="f64 for fine, high-frame-rate runs on CUDA (see acgsim/ti_setup.py); Metal is f32 only")
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="scene build kwargs, e.g. radius=0.004")
    ap.add_argument("--param", nargs="*", default=[], help="SimParams fields after the build, "
                    "e.g. fluid_wall_density=true 'fluid_cohesion_fade=[0.2,0.5]'")
    ap.add_argument("--export", default=None, help="frames to write, start:stop:step[,...] or 'shots' "
                    "(the frames of the scene's shots; default: all)")
    args = ap.parse_args()

    from acgsim import ti_setup

    ti_setup.init(args.arch, args.cpu_threads, precision=args.precision)
    from acgsim.world import World

    kwargs = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        kwargs[k] = json.loads(v)
    mod = load_scene_module(args.scene)
    scene = mod.build(**kwargs)
    build = inspect.signature(mod.build).bind(**kwargs)
    build.apply_defaults()  # the scene's arguments in effect, defaults included
    for kv in args.param:
        k, v = kv.split("=", 1)
        if not hasattr(scene.params, k):
            raise SystemExit(f"SimParams has no field '{k}'")
        setattr(scene.params, k, json.loads(v))
    t0 = time.perf_counter()
    world = World(scene)
    print(f"[sim] {scene.name}: {world.n} particles (capacity {world.capacity}), hash grid "
          f"{world.grid.n_buckets} buckets ({world.grid.memory_mb():.1f} MB), setup {time.perf_counter() - t0:.2f}s")
    if world.fluid is not None:
        f = world.fluid
        print(f"[sim] rho0={f.rho0:.4g} rest-neighbours={f.n_rest} eps={f.eps:.3g}")

    out = Path(args.out) if args.out else None
    writer = None
    if out:
        from acgsim.config import parse_frames
        from acgsim.export import FrameWriter

        out.mkdir(parents=True, exist_ok=True)
        meta = {**world.static_metadata(), "build": dict(build.arguments)}
        if not args.frames and (out / "scene.json").exists():  # a refresh: only the render settings may change
            old = json.loads((out / "scene.json").read_text())
            new = json.loads(json.dumps(meta))
            changed = sorted(k for k in old.keys() | new.keys() if k != "render" and old.get(k) != new.get(k))
            if changed:
                raise SystemExit(f"{out} was simulated with other {changed}: give the --set, --param and "
                                 f"--precision of that run")
        (out / "scene.json").write_text(json.dumps(meta))
        writer = FrameWriter(out / "frames")
        spec = ",".join(s["frames"] for s in scene.render.get("shots", [])) if args.export == "shots" else args.export
        if args.export == "shots" and not spec:
            raise SystemExit("--export shots: the scene has no shots")
        export = set(parse_frames(spec)) if spec else None
    viewer = None
    if args.snap:
        from viewer.snapshot import Snapshotter

        viewer = Snapshotter(world, scene.render.get("preview_camera"))
        (Path(args.out or f"out/{scene.name}") / "snaps").mkdir(parents=True, exist_ok=True)

    import taichi as ti

    t_sim, frame_ms = 0.0, []
    for fr in range(args.frames):
        t1 = time.perf_counter()
        world.step_frame()
        ti.sync()
        frame_ms.append(1000 * (time.perf_counter() - t1))
        t_sim += frame_ms[-1] / 1000
        if writer and (export is None or fr in export):
            writer.put(fr, world.export_frame())
        if viewer and (fr % args.snap == 0 or fr == args.frames - 1):
            viewer.save(Path(args.out or f"out/{scene.name}") / "snaps" / f"{fr:05d}.png")
        if fr % 20 == 0 or fr == args.frames - 1:
            v = world.v.to_numpy()[: world.n]
            fastest = np.linalg.norm(v, axis=1).max() if world.n else 0.0  # a scene can start empty (an emitter)
            print(f"[sim] frame {fr:4d}  n={world.n:7d}  max|v|={fastest:6.2f} m/s  "
                  f"avg {1000 * t_sim / (fr + 1):7.1f} ms/frame")
    if writer:
        writer.close()
    if args.frames:
        steady = float(np.median(frame_ms[min(3, len(frame_ms) - 1):]))  # the first frames compile kernels
        print(f"[sim] done: {args.frames} frames in {t_sim:.1f}s ({1000 * t_sim / args.frames:.1f} ms/frame, "
              f"steady {steady:.1f} ms/frame, {world.n} particles)")


if __name__ == "__main__":
    main()
