"""Turn an exported simulation into a video: water surface, whitewater and wet maps -> Cycles -> MP4.

    python scripts/make_video.py out/backyard --timeline 0:390:2,390:480:1,480:600:2 \
        --res 1280 720 --samples 128 --fps 30 --out renders/backyard_preview

The timeline lists which simulation frames go into the video, in order. Rendering every second
60 Hz frame and playing at 30 fps is real time; rendering every frame is a 2x slow motion.

Stages, spread over --gpus GPUs (one process per GPU at a time):
  1. render/reconstruct.py  the water surface of the timeline's frames (parameters: the scene's
                            "surface" settings), in interleaved chunks
     render/whitewater.py   spray, foam and bubbles, if whitewater.enabled (sequential, one GPU)
     render/wetmaps.py      wet deck, tub and bodies, if wet.enabled (sequential, one GPU)
  2. Blender (render/blender/render.py), frames dealt round-robin
  3. ffmpeg
Finished files are reused, so an interrupted run can simply be restarted; every output directory
remembers the settings it was made with and refuses to mix in files made with other settings
(--force redoes everything instead). Looks can be changed without editing the scene: --look a.json
and --set water.density=1.5 (render/blender/acgblend/settings.py), for all stages alike.

On a multi-GPU Linux machine use --device CUDA (OPTIX only pays off on GPUs with RT cores, which
e.g. the A100 does not have).
"""

import argparse
import os
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "render" / "blender"))
from acgblend.settings import resolve  # noqa: E402  (plain Python: no Blender needed)
from acgsim.config import parse_frames  # noqa: E402
from acgsim.export import frame_files, load_meta  # noqa: E402
from gpujobs import GpuPool  # noqa: E402

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def surface_flags(surface: dict) -> list:
    flags = []
    for key in ("voxel", "kernel", "iso", "smooth", "kr", "centre_smoothing", "stats_radius", "calm_blur", "droplets"):
        flags += [f"--{key.replace('_', '-')}", surface[key]]
    flags += ["--calm-speeds", *surface["calm_speeds"]]
    flags += ["--ghosts", *surface["ghosts"]] if surface["ghosts"] else []
    return flags


def prepare(args, cfg, frames, pool):
    """Stage 1: water surfaces in chunks, whitewater and wet maps (sequential) next to them."""
    py, force = sys.executable, ["--force"] if args.force else []
    upto = f"0:{max(frames) + 1}"  # sequential stages need every exported frame up to the last one
    if cfg["whitewater"]["enabled"]:
        pool.add([py, ROOT / "render/whitewater.py", args.sim, "--frames", upto, "--out", cfg["whitewater"]["dir"],
                  *force])
    if cfg["wet"]["enabled"]:
        pool.add([py, ROOT / "render/wetmaps.py", args.sim, "--frames", upto, "--out", cfg["wet"]["dir"], *force])
    chunks = max(1, 2 * args.gpus)
    remesh = [] if args.remesh else ["--skip-existing"]
    for k in range(chunks):
        mine = frames[k::chunks]
        if mine:
            pool.add([py, ROOT / "render/reconstruct.py", args.sim, "--frames", ",".join(map(str, mine)),
                      "--out", cfg["surface"]["dir"], *surface_flags(cfg["surface"]), *remesh, *force])
    pool.run()


def render(args, frames, pool):
    """Stage 2: Cycles frames, dealt round-robin to one Blender per GPU."""
    for g in range(args.gpus):
        mine = frames[g::args.gpus]
        if not mine:
            continue
        cmd = [BLENDER, "-b", "--factory-startup", "-P", ROOT / "render/blender/render.py", "--",
               "--sim", args.sim, "--frames", ",".join(str(f) for f in mine), "--timeline", args.timeline,
               "--samples", args.samples,
               "--res", *args.res, "--out", args.out, "--device", args.device, "--skip-existing"]
        cmd += ["--look", *args.look] if args.look else []
        cmd += ["--set", *args.set] if args.set else []
        cmd += ["--force"] if args.force else []
        pool.add(cmd)
    pool.run()


def encode(args, frames):
    """Stage 3: the timeline's frames, renumbered 0..N-1, into an H.264 MP4 next to the frame folder."""
    import imageio_ffmpeg

    out = Path(args.out)
    images = [out / f"{f:05d}.png" for f in frames]
    missing = [f for f in images if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frames missing, e.g. {missing[0]}")
    with tempfile.TemporaryDirectory() as tmp:
        for k, f in enumerate(images):
            os.symlink(f.resolve(), Path(tmp) / f"{k:05d}.png")
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", args.fps,
               "-i", Path(tmp) / "%05d.png", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", out.with_suffix(".mp4")]
        print("$", " ".join(str(c) for c in cmd), flush=True)
        import subprocess

        subprocess.run([str(c) for c in cmd], check=True)
    print(f"video: {out.with_suffix('.mp4')} ({len(images)} frames, {len(images) / args.fps:.1f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--res", type=int, nargs=2, default=(1280, 720))
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", required=True, help="directory for the PNG frames; the MP4 is written next to it")
    ap.add_argument("--look", nargs="*", default=[], help="look files layered over the scene's render settings")
    ap.add_argument("--set", nargs="*", default=[], help="single render settings, e.g. water.density=1.5")
    ap.add_argument("--remesh", action="store_true", help="rebuild water meshes even if they exist")
    ap.add_argument("--force", action="store_true", help="redo every stage, also into directories made otherwise")
    ap.add_argument("--gpus", type=int, default=1, help="parallel processes, one per GPU")
    ap.add_argument("--device", default="METAL" if platform.system() == "Darwin" else "CUDA")
    ap.add_argument("--dry-run", action="store_true", help="print the jobs of every stage, run nothing")
    args = ap.parse_args()

    cfg = resolve(load_meta(args.sim).get("render", {}), args.look, args.set)
    files = frame_files(args.sim)
    frames = [f for f in parse_frames(args.timeline) if f in files]
    skipped = len(parse_frames(args.timeline)) - len(frames)
    if skipped:
        print(f"note: {skipped} timeline frames were not exported", flush=True)
    pool = GpuPool(args.gpus, dry_run=args.dry_run)
    prepare(args, cfg, frames, pool)
    render(args, frames, pool)
    if not args.dry_run:
        encode(args, frames)


if __name__ == "__main__":
    main()
