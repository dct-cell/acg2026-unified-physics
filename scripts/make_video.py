"""Turn an exported simulation into a video: water surface, whitewater and wet maps -> Cycles -> MP4,
with its sound.

    python scripts/make_video.py out/backyard --timeline 0:390:2,390:480:1,480:600:2 \
        --res 1280 720 --samples 128 --fps 30 --out renders/backyard_preview
    python scripts/make_video.py out/balloon --shots --res 1920 1080 --samples 512 --gpus 8 \
        --out renders/balloon_final

The timeline lists which simulation frames go into the video, in order. Rendering every second
60 Hz frame and playing at 30 fps is real time; rendering every frame is a 2x slow motion. With
--shots the scene's shot list (render settings "shots") is the video instead: every shot is
rendered into <out>/<shot>/ with its own camera (render/camera_track.py) and look, encoded as
<out>/<shot>.mp4, and the shots are joined (cuts or crossfades) into <out>.mp4. The framing of
the shots can be checked in seconds, without rendering:
    python render/storyboard.py out/balloon --out renders/storyboard_balloon.png

Stages, spread over --gpus GPUs (one process per GPU at a time):
  1. render/reconstruct.py  the water surface of the timeline's frames (parameters: the scene's
                            "surface" settings), in interleaved chunks
     render/whitewater.py   spray, foam and bubbles, if whitewater.enabled (sequential, one GPU)
     render/wetmaps.py      wet deck, tub and bodies, if wet.enabled (sequential, one GPU)
  2. Blender (render/blender/render.py), frames dealt round-robin
     audio/events.py        what makes a sound in the simulation (CPU, next to the renders)
  3. ffmpeg: the render settings' "grade" (warmth, vignette, grain; changing it needs no new render),
     then the shots joined; the edit (which frames play when) goes to <out>.edit.json
  4. audio/mix.py: the soundtrack (<out>.wav), muxed into <out>.mp4 (--no-audio leaves it silent)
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
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from render.blender.acgblend.settings import resolve  # noqa: E402  (plain Python: no Blender needed)
from acgsim.config import parse_frames  # noqa: E402
from acgsim.export import frame_files, load_meta  # noqa: E402
from gpujobs import GpuPool, blender, describe  # noqa: E402
from render.edit import Edit, fade_seconds  # noqa: E402


def surface_flags(surface: dict) -> list:
    flags = []
    for key in ("voxel", "kernel", "iso", "smooth", "kr", "centre_smoothing", "stats_radius", "calm_blur", "droplets"):
        flags += [f"--{key.replace('_', '-')}", surface[key]]
    flags += ["--calm-speeds", *surface["calm_speeds"]]
    flags += ["--ghosts", *surface["ghosts"]] if surface["ghosts"] else []
    return flags


def prepare(args, cfg, frames, pool):
    """Stage 1: water surfaces in chunks, whitewater and wet maps (sequential) next to them (none of it
    for the particle view), and whatever was queued before (camera paths)."""
    if cfg["view"] != "particles":
        py, force = sys.executable, ["--force"] if args.force else []
        upto = f"0:{max(frames) + 1}"  # sequential stages need every exported frame up to the last one
        if cfg["whitewater"]["enabled"]:
            pool.add([py, ROOT / "render/whitewater.py", args.sim, "--frames", upto, "--out",
                      cfg["whitewater"]["dir"], *looks(args), *force])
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


def looks(args) -> list:
    """The --look and --set options, passed on to every stage."""
    return (["--look", *args.look] if args.look else []) + (["--set", *args.set] if args.set else [])


def render(args, jobs, pool):
    """Stage 2: Cycles frames; every job (out dir, frames, timeline, shot) is dealt round-robin to
    one Blender per GPU (a frame the timeline shows twice is rendered once)."""
    for out, frames, timeline, shot in jobs:
        frames = list(dict.fromkeys(frames))
        for g in range(args.gpus):
            mine = frames[g::args.gpus]
            if not mine:
                continue
            cmd = blender(ROOT / "render/blender/render.py", "--sim", args.sim, "--frames", ",".join(map(str, mine)),
                          "--timeline", timeline, "--samples", args.samples, "--res", *args.res, "--out", out,
                          "--device", args.device, "--skip-existing")
            cmd += ["--shot", shot] if shot else []
            cmd += looks(args)
            cmd += ["--force"] if args.force else []
            pool.add(cmd)
    pool.run()


def ffmpeg(cmd):
    import subprocess

    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *[str(c) for c in cmd]]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def grade_filters(grade: dict) -> list:
    """ffmpeg filters of the render settings' "grade", applied to the 16-bit frames when encoding."""
    chain = []
    if grade["warmth"]:  # red up, blue down by this share
        w = grade["warmth"]
        chain.append(f"colorchannelmixer=rr={1 + w:.4f}:bb={1 - w:.4f}")
    if grade["vignette"]:
        chain.append(f"vignette=angle={grade['vignette']:.4f}")
    chain.append("format=yuv420p")
    if grade["grain"]:
        chain.append(f"noise=alls={grade['grain']:.2f}:allf=t")
    return chain


def encode(frame_dir: Path, frames, fps, target: Path, grade: dict):
    """Stage 3: the frames, renumbered 0..N-1, graded into an H.264 MP4."""
    images = [frame_dir / f"{f:05d}.png" for f in frames]
    missing = [f for f in images if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frames missing, e.g. {missing[0]}")
    with tempfile.TemporaryDirectory() as tmp:
        for k, f in enumerate(images):
            os.symlink(f.resolve(), Path(tmp) / f"{k:05d}.png")
        ffmpeg(["-framerate", fps, "-i", Path(tmp) / "%05d.png", "-vf", ",".join(grade_filters(grade)),
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                target])
    print(f"video: {target} ({len(images)} frames, {len(images) / fps:.1f} s)")


def join(videos, edit: Edit, target: Path):
    """The shots' videos in order, cut or crossfaded as the edit says."""
    shots = edit.shots
    if not any(s["fade"] for s in shots[1:]):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            fh.write("".join(f"file '{Path(v).resolve()}'\n" for v in videos))
        ffmpeg(["-f", "concat", "-safe", "0", "-i", fh.name, "-c", "copy", "-movflags", "+faststart", target])
        os.unlink(fh.name)
        return
    inputs, chain = [], []
    for k, v in enumerate(videos):  # xfade needs inputs of one frame rate and time base
        inputs += ["-i", v]
        chain.append(f"[{k}:v]fps={edit.fps:g},settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[s{k}]")
    # runs of shots joined by crossfades become one stream each (xfade), the runs are then concatenated
    # (an xfade standing in for a cut would end the stream when it reaches the end of its first input)
    runs, last, run_start = [], "[s0]", shots[0]["start"]
    for k in range(1, len(shots)):
        d = shots[k]["fade"]
        if d > 0:  # the run's stream starts with its first shot: shot k joins it at its start
            offset = shots[k]["start"] - run_start
            chain.append(f"{last}[s{k}]xfade=transition=fade:duration={d:.3f}:offset={offset:.3f}[x{k}]")
            last = f"[x{k}]"
        else:
            runs.append(last)
            last, run_start = f"[s{k}]", shots[k]["start"]
    runs.append(last)
    if len(runs) > 1:
        chain.append(f"{''.join(runs)}concat=n={len(runs)}:v=1:a=0[joined]")
        last = "[joined]"
    ffmpeg([*inputs, "-filter_complex", ";".join(chain), "-map", last, "-c:v", "libx264", "-preset", "slow",
            "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", target])


def ascending_runs(frames):
    """The frames cut where they go back in time (a time line that replays part of itself)."""
    runs = [[]]
    for f in frames:
        if runs[-1] and f <= runs[-1][-1]:
            runs.append([])
        runs[-1].append(f)
    return [r for r in runs if r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("--timeline", default=None, help="the video's simulation frames (or use --shots)")
    ap.add_argument("--shots", nargs="*", default=None, help="render the scene's shots (all, or these names)")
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
    ap.add_argument("--no-audio", action="store_true", help="no soundtrack")
    ap.add_argument("--dry-run", action="store_true", help="print the jobs of every stage, run nothing")
    args = ap.parse_args()

    if (args.timeline is None) == (args.shots is None):
        raise SystemExit("give either --timeline or --shots")
    cfg = resolve(load_meta(args.sim).get("render", {}), args.look, args.set)
    args.no_audio = args.no_audio or cfg["view"] == "particles"  # the particle view is for comparisons
    files = frame_files(args.sim)
    out = Path(args.out)
    if args.shots is None:
        shots = [{"name": None, "frames": args.timeline, "transition": "cut"}]
    else:
        shots = [s for s in cfg["shots"] if not args.shots or s["name"] in args.shots]
        if not shots:
            raise SystemExit(f"no such shots (the scene has {[s['name'] for s in cfg['shots']]})")
    jobs = []
    for shot in shots:
        frames = [f for f in parse_frames(shot["frames"]) if f in files]
        if shot["name"] and len(ascending_runs(frames)) > 1:
            raise SystemExit(f"shot {shot['name']} goes back in time ({shot['frames']}): make the replay a shot")
        skipped = len(parse_frames(shot["frames"])) - len(frames)
        if skipped:
            print(f"note: {skipped} frames of {shot['name'] or 'the timeline'} were not exported", flush=True)
        jobs.append((out / shot["name"] if shot["name"] else out, frames, shot["frames"], shot["name"]))
    pool = GpuPool(args.gpus, dry_run=args.dry_run)
    if args.shots is not None:  # camera paths (CPU), next to the GPU stages
        pool.add([sys.executable, ROOT / "render/camera_track.py", args.sim, "--shots", *[s["name"] for s in shots],
                  *looks(args)])
    prepare(args, cfg, sorted({f for _, frames, _, _ in jobs for f in frames}), pool)
    events = None
    if not args.no_audio:  # needs the whitewater of stage 1; a CPU job, so it runs beside the GPU pool
        cmd = [sys.executable, ROOT / "audio/events.py", args.sim, *looks(args)] + (["--force"] if args.force else [])
        print(f"[cpu] {describe([str(c) for c in cmd])}", flush=True)
        if not args.dry_run:
            events = subprocess.Popen([str(c) for c in cmd])
    render(args, jobs, pool)
    if args.dry_run:
        return
    clip = out.with_suffix(".mp4")
    meta = load_meta(args.sim)
    if args.shots is None:
        encode(out, jobs[0][1], args.fps, clip, cfg["grade"])
        edit = Edit(Path(args.sim).resolve(), meta["fps"], args.fps,
                    [{"name": "timeline" if k == 0 else f"timeline_{k + 1}", "frames": run, "fade": 0.0,
                      "grade": cfg["grade"]} for k, run in enumerate(ascending_runs(jobs[0][1]))])
    else:
        videos, cuts = [], []
        for (frame_dir, frames, _, name), shot in zip(jobs, shots):
            grade = resolve(meta.get("render", {}), args.look, args.set, shot=name)["grade"]
            encode(frame_dir, frames, args.fps, out / f"{name}.mp4", grade)
            videos.append(out / f"{name}.mp4")
            cuts.append({"name": name, "frames": frames, "fade": fade_seconds(shot.get("transition")), "grade": grade})
        edit = Edit(Path(args.sim).resolve(), meta["fps"], args.fps, cuts)
        join(videos, edit, clip)
    edit.write(out.with_suffix(".edit.json"))
    print(f"clip: {clip} ({len(shots)} shots, {edit.length:.1f} s)")
    if events is not None and events.wait() != 0:
        print("warning: detecting the sound events failed (see above); the clip stays silent", flush=True)
    elif events is not None:
        from audio.mix import score_clip

        score_clip(out.with_suffix(".edit.json"), clip, args.look, args.set)


if __name__ == "__main__":
    main()
