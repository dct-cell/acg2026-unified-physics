"""Turn an exported simulation into a video: surface reconstruction -> Cycles frames -> MP4.

    python scripts/make_video.py out/backyard --timeline 0:390:2,390:480:1,480:600:2 \
        --res 1280 720 --samples 128 --fps 30 --out renders/backyard_preview

The timeline lists which simulation frames go into the video, in order. Rendering every second
60 Hz frame and playing at 30 fps is real time; rendering every frame is a 2x slow motion.
Finished meshes and images are reused, so an interrupted run can simply be restarted; both
directories remember the settings they were made with and refuse to mix in frames made with
other settings (--force re-renders everything instead).

Looks can be changed without editing the scene: --look a.json (same structure as the scene's
render settings) and --set water.density=1.5 (see render/blender/acgblend/settings.py).

On a multi-GPU Linux machine, --gpus 8 renders with one Blender per GPU (--device CUDA; OPTIX only
pays off on GPUs with RT cores, which e.g. the A100 does not have).
"""

import argparse
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim.config import parse_frames  # noqa: E402

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def render(args, frames):
    """Cycles frames; with several GPUs the frames are dealt round-robin to one Blender per GPU."""
    jobs = []
    for g in range(args.gpus):
        mine = frames[g::args.gpus]
        if not mine:
            continue
        cmd = [BLENDER, "-b", "--factory-startup", "-P", ROOT / "render/blender/render.py", "--",
               "--sim", args.sim, "--frames", ",".join(str(f) for f in mine), "--samples", args.samples,
               "--res", *args.res, "--out", args.out, "--device", args.device, "--mesh-dir", args.mesh_dir,
               "--skip-existing"]
        cmd += ["--look", *args.look] if args.look else []
        cmd += ["--set", *args.set] if args.set else []
        cmd += ["--force"] if args.force else []
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)) if args.gpus > 1 else None
        print(f"$ [gpu {g}] blender ... {len(mine)} frames", flush=True)
        jobs.append(subprocess.Popen([str(c) for c in cmd], env=env))
    if any(j.wait() != 0 for j in jobs):
        raise SystemExit("a Blender process failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--res", type=int, nargs=2, default=(1280, 720))
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", required=True, help="directory for the PNG frames; the MP4 is written next to it")
    ap.add_argument("--mesh-dir", default="mesh", help="water surfaces in <sim>/<mesh-dir>")
    ap.add_argument("--look", nargs="*", default=[], help="look files layered over the scene's render settings")
    ap.add_argument("--set", nargs="*", default=[], help="single render settings, e.g. water.density=1.5")
    ap.add_argument("--remesh", action="store_true", help="rebuild water meshes even if they exist")
    ap.add_argument("--force", action="store_true", help="re-render into directories made with other settings")
    ap.add_argument("--gpus", type=int, default=1, help="parallel Blender processes, one per GPU")
    ap.add_argument("--device", default="METAL" if platform.system() == "Darwin" else "CUDA")
    args = ap.parse_args()

    frames = parse_frames(args.timeline)
    py = sys.executable
    remesh = [] if args.remesh else ["--skip-existing"]
    run([py, ROOT / "render/reconstruct.py", args.sim, "--frames", args.timeline, "--out", args.mesh_dir, *remesh]
        + (["--force"] if args.force else []))
    render(args, frames)

    import imageio_ffmpeg

    out = Path(args.out)
    images = [out / f"{f:05d}.png" for f in frames]
    missing = [f for f in images if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frames missing, e.g. {missing[0]}")
    with tempfile.TemporaryDirectory() as tmp:  # renumber the selected frames 0..N-1 for ffmpeg
        for k, f in enumerate(images):
            os.symlink(f.resolve(), Path(tmp) / f"{k:05d}.png")
        run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", args.fps,
             "-i", Path(tmp) / "%05d.png", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", out.with_suffix(".mp4")])
    print(f"video: {out.with_suffix('.mp4')} ({len(images)} frames, {len(images) / args.fps:.1f} s)")


if __name__ == "__main__":
    main()
