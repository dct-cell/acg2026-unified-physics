"""The compilation (60-90 s): a title, the two clips with what couples to what written in, the
simulation side by side with its render, and credits.

    python scripts/compile_film.py --balloon renders/balloon_final --backyard renders/backyard_final \
        --particles renders/balloon_particles --split balloon:impact --author "Your Name" \
        --out renders/film.mp4

The clips are what make_video.py --shots makes: <clip>.mp4 (with its sound), <clip>.edit.json and the
frames of every shot in <clip>/<shot>/. The split screen needs the same shot rendered as particles:
    python scripts/make_video.py out/balloon --shots impact --look experiments/looks/particles.json \
        --res 1920 1080 --samples 128 --gpus 8 --out renders/balloon_particles
FILM below holds the words (cards, notes, credits); --font takes a font with CJK glyphs for other
languages (the default, DejaVu Sans, comes with matplotlib).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim.export import frame_files, load_meta, npz_shape  # noqa: E402
from audio import synth  # noqa: E402
from audio.library import RECORDINGS, Library  # noqa: E402
from audio.mix import GARDEN_LUFS, db, loudness  # noqa: E402
from make_video import ffmpeg, grade_filters  # noqa: E402
from render.blender.acgblend.settings import resolve  # noqa: E402
from render.edit import Edit  # noqa: E402

FPS = 30
SIZE = (1920, 1080)
FILM = {
    "title": ("Unified Particle Simulation",
              "PBF water  ·  XPBD cloth  ·  shape-matched rigid bodies  ·  two-way coupling"),
    "balloon": {
        "card": ("Water balloon", "a dart, a balloon, a tub of water  ·  filmed at 480 frames per second"),
        "notes": {
            "pop": ("RIGID → CLOTH", "The dart's point cuts the latex; the crack runs at ~20 m/s."),
            "replay": ("CLOTH → FLUID", "The stretched rubber snaps back faster than the water can fall."),
            "fall": ("FLUID", "{particles} water particles in one position-based solver."),
            "impact": ("FLUID ↔ FLUID", "Crater, crown and rebound jet: the ball meets the tub at 4.5 m/s."),
            "jet": ("FLUID → SOLID", "Spray, foam and bubbles from the same particles; the wood gets wet."),
        },
    },
    "backyard": {
        "card": ("Backyard", "a watering can, a hammock and three rubber ducks"),
        "notes": {
            "opening": ("FLUID → CLOTH", "The water's weight stretches the canvas."),
            "ducks": ("RIGID ↔ FLUID", "Shape-matched ducks drop in, splash and float."),
            "pour": ("FLUID", "The stream follows the spout as the can is tipped."),
            "slip": ("CLOTH → FLUID, RIGID", "A corner slips off its post: the hammock tips and spills."),
            "cascade": ("FLUID → RIGID", "The water washes the ducks out onto the deck."),
        },
    },
    "split": ("SIMULATION", "RENDER  ·  Blender Cycles"),
    "credits": ["Simulation, rendering and sound: {author}", "Taichi  ·  Blender Cycles  ·  NumPy and SciPy",
                "Models, textures and skies: Poly Haven (CC0)", "{sounds}", "ACG 2026"],
}


# ------------------------------------------------------------------------------------------ text
class Type:
    def __init__(self, font=None):
        import matplotlib.font_manager as fm

        self.regular = font or fm.findfont(fm.FontProperties(family="DejaVu Sans"))
        self.bold = font or fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))

    def face(self, size, bold=False):
        return ImageFont.truetype(self.bold if bold else self.regular, size)


def backdrop(clip, t, dim=0.35):
    """A frame of a clip, blurred and darkened (the ground of a card)."""
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "f.png"
        ffmpeg(["-ss", f"{t:.3f}", "-i", clip, "-frames:v", "1", png])
        img = Image.open(png).convert("RGB").resize(SIZE)
    return Image.eval(img.filter(ImageFilter.GaussianBlur(18)), lambda v: int(v * dim))


def wrap(draw, text, face, width):
    """The text broken into lines at spaces, each at most `width` pixels wide."""
    lines = [""]
    for word in text.split(" "):
        trial = f"{lines[-1]} {word}".strip()
        if lines[-1] and draw.textlength(trial, font=face) > width:
            lines.append(word)
        else:
            lines[-1] = trial
    return lines


def card(ground, lines, type_):
    """Lines of (text, size, bold, alpha) centred on the ground image, long ones wrapped."""
    img = ground.copy()
    draw = ImageDraw.Draw(img)
    rows = []  # (text, face, alpha, gap after)
    for text, size, bold, alpha in lines:
        face = type_.face(size, bold)
        parts = wrap(draw, text, face, 0.8 * SIZE[0])
        rows += [(part, face, alpha, 12 if k < len(parts) - 1 else 30) for k, part in enumerate(parts)]
    heights = [draw.textbbox((0, 0), text, font=face)[3] for text, face, _, _ in rows]
    y = (SIZE[1] - sum(heights) - sum(gap for *_, gap in rows[:-1])) / 2
    for (text, face, alpha, gap), h in zip(rows, heights):
        w = draw.textlength(text, font=face)
        draw.text(((SIZE[0] - w) / 2, y), text, font=face, fill=(int(255 * alpha),) * 3)
        y += h + gap
    return img


def note(label, text, type_):
    """A caption for the lower left: a small label over a line of text, on a dark translucent band."""
    big, small = type_.face(40), type_.face(28, bold=True)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    w = int(max(probe.textlength(text, font=big), probe.textlength(label, font=small))) + 80
    img = Image.new("RGBA", (w, 140), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, w - 1, 139), radius=14, fill=(0, 0, 0, 120))
    draw.text((40, 20), label, font=small, fill=(255, 214, 120, 255))
    draw.text((40, 62), text, font=big, fill=(255, 255, 255, 255))
    return img


# ------------------------------------------------------------------------------------------ sound
def has_audio(video):
    import imageio_ffmpeg

    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(video)], capture_output=True, text=True)
    return "Audio:" in probe.stderr


def garden_wav(seconds, path, rng):
    """The garden for a card: the recording if it is there, else synthesised, at GARDEN_LUFS + 6."""
    n = int(seconds * synth.SR)
    bed = Library(["garden"]).bed("garden")
    air = np.resize(bed, (n, 2)) if bed is not None else \
        np.stack([synth.garden(synth.SR, n, rng), synth.garden(synth.SR, n, rng)], 1)
    air = air * db(GARDEN_LUFS + 6.0 - loudness(air))
    from scipy.io import wavfile

    wavfile.write(path, synth.SR, air.astype(np.float32))


# ------------------------------------------------------------------------------------------ segments
ENCODE = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS),
          "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2"]


def fades(seconds, fade=0.5):
    return (f"fade=t=in:st=0:d={fade},fade=t=out:st={seconds - fade:.3f}:d={fade}",
            f"afade=t=in:st=0:d={fade},afade=t=out:st={seconds - fade:.3f}:d={fade}")


def still_segment(img, seconds, target, tmp, rng):
    png, wav = Path(tmp) / f"{target.stem}.png", Path(tmp) / f"{target.stem}.wav"
    img.save(png)
    garden_wav(seconds, wav, rng)
    vf, af = fades(seconds)
    ffmpeg(["-loop", "1", "-t", f"{seconds:.3f}", "-framerate", FPS, "-i", png, "-i", wav, "-vf", f"{vf},format=yuv420p",
            "-af", af, "-shortest", *ENCODE, target])


def clip_segment(clip, notes, target, tmp, type_):
    """A clip with its notes, each over its shot (faded in and out), the whole faded at both ends."""
    edit = Edit.read(Path(f"{clip}.edit.json"))
    video = Path(f"{clip}.mp4")
    inputs, last = ["-i", video], "[base]"
    chain = [f"[0:v]scale={SIZE[0]}:{SIZE[1]}:flags=lanczos,setsar=1[base]"]  # previews are rendered smaller
    k = 0
    for shot in edit.shots:
        if shot["name"] not in notes:
            continue
        k += 1
        png = Path(tmp) / f"{Path(clip).name}_{shot['name']}.png"
        note(*notes[shot["name"]], type_).save(png)
        a = shot["start"] + (shot["fade"] or 0.0) + 0.3
        b = shot["start"] + shot["duration"] - 0.3
        inputs += ["-loop", "1", "-t", f"{edit.length:.3f}", "-i", png]
        chain.append(f"[{k}:v]format=rgba,fade=t=in:st={a:.3f}:d=0.4:alpha=1,"
                     f"fade=t=out:st={b - 0.4:.3f}:d=0.4:alpha=1[n{k}]")
        chain.append(f"{last}[n{k}]overlay=x=80:y=H-h-80:enable='between(t,{a:.3f},{b:.3f})'[v{k}]")
        last = f"[v{k}]"
    vf, af = fades(edit.length)
    chain.append(f"{last}{vf},format=yuv420p[out]")
    if has_audio(video):
        audio = ["-map", "0:a:0", "-af", af]
    else:  # a clip made with --no-audio: silence, so that every part has a sound track for the join
        inputs += ["-f", "lavfi", "-t", f"{edit.length:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        audio = ["-map", f"{k + 1}:a:0"]
    ffmpeg([*inputs, "-filter_complex", ";".join(chain), "-map", "[out]", *audio, "-t", f"{edit.length:.3f}",
            *ENCODE, target])


def split_segment(clip, particles, shot_name, cfg, n_particles, target, tmp, type_):
    """One shot as the simulation (particles, left) and as rendered (right); the divider sweeps from
    the right to the left over the shot, so it ends as the render. Graded as the shot was (the edit
    records it; else the scene's grade)."""
    edit = Edit.read(Path(f"{clip}.edit.json"))
    shot = next(s for s in edit.shots if s["name"] == shot_name)
    grade = shot.get("grade") or cfg["grade"]
    frames = [f for f in shot["frames"] if (Path(particles) / shot_name / f"{f:05d}.png").exists()]
    if len(frames) < len(shot["frames"]):
        raise SystemExit(f"{particles}/{shot_name} lacks {len(shot['frames']) - len(frames)} frames of the shot")
    left_label, right_label = FILM["split"]
    labels = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(labels)
    face = type_.face(30, bold=True)
    draw.text((60, 50), f"{left_label}  ·  {n_particles} particles", font=face, fill=(255, 255, 255, 230))
    w = draw.textlength(right_label, font=face)
    draw.text((SIZE[0] - 60 - w, 50), right_label, font=face, fill=(255, 255, 255, 230))
    seq = Path(tmp) / f"split_{shot_name}"
    seq.mkdir()
    for k, f in enumerate(frames):
        sim = Image.open(Path(particles) / shot_name / f"{f:05d}.png").convert("RGB").resize(SIZE)
        ren = Image.open(Path(clip) / shot_name / f"{f:05d}.png").convert("RGB").resize(SIZE)
        u = k / max(len(frames) - 1, 1)
        x = int(SIZE[0] * (0.8 - 0.6 * (u * u * (3 - 2 * u))))  # smoothstep from 80 % to 20 % of the width
        img = ren.copy()
        img.paste(sim.crop((0, 0, x, SIZE[1])), (0, 0))
        ImageDraw.Draw(img).rectangle((x - 2, 0, x + 1, SIZE[1]), fill=(255, 255, 255))
        img = Image.alpha_composite(img.convert("RGBA"), labels).convert("RGB")
        img.save(seq / f"{k:05d}.png")
    seconds = len(frames) / FPS
    vf, af = fades(seconds)
    looks = [f for f in grade_filters(grade) if not f.startswith("format=")]
    if has_audio(Path(f"{clip}.mp4")):
        sound = ["-ss", f"{shot['start']:.3f}", "-t", f"{seconds:.3f}", "-i", f"{clip}.mp4"]
    else:
        sound = ["-f", "lavfi", "-t", f"{seconds:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    ffmpeg(["-framerate", FPS, "-i", seq / "%05d.png", *sound, "-map", "0:v", "-map", "1:a:0",
            "-vf", ",".join([*looks, vf, "format=yuv420p"]), "-af", af, "-t", f"{seconds:.3f}", *ENCODE, target])


def concat(parts, target):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
    ffmpeg(["-f", "concat", "-safe", "0", "-i", fh.name, "-c", "copy", "-movflags", "+faststart", target])
    os.unlink(fh.name)


def particle_count(edit, shot_name):
    """Water particles in the middle frame of a shot, as "6.1 million"."""
    shot = next(s for s in edit.shots if s["name"] == shot_name)
    files = frame_files(edit.sim)
    f = shot["frames"][len(shot["frames"]) // 2]
    n = npz_shape(files[f], "fluid_x")[0] if f in files else 0
    return f"{n / 1e6:.1f} million" if n >= 1e6 else f"{n / 1e3:.0f} thousand"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--balloon", required=True, help="clip made by make_video.py --shots (without .mp4)")
    ap.add_argument("--backyard", required=True)
    ap.add_argument("--particles", default=None, help="the split-screen shot rendered as particles (directory)")
    ap.add_argument("--split", default="balloon:impact", help="clip:shot for the split screen")
    ap.add_argument("--author", default="Your Name")
    ap.add_argument("--font", default=None, help="a .ttf/.ttc for the words (e.g. one with CJK glyphs)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    type_ = Type(args.font)
    rng = np.random.default_rng(0)
    clips = {"balloon": Path(args.balloon.removesuffix(".mp4")), "backyard": Path(args.backyard.removesuffix(".mp4"))}
    edits = {k: Edit.read(Path(f"{c}.edit.json")) for k, c in clips.items()}
    out = Path(args.out)
    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        seg = lambda name: Path(tmp) / f"{len(parts):02d}_{name}.mp4"  # noqa: E731
        title, subtitle = FILM["title"]
        ground = backdrop(f"{clips['balloon']}.mp4", edits["balloon"].length * 0.55)
        parts.append(seg("title"))
        still_segment(card(ground, [(title, 84, True, 1.0), (subtitle, 34, False, 0.85),
                                    (f"ACG 2026  ·  {args.author}", 30, False, 0.7)], type_), 5.0, parts[-1], tmp, rng)
        for name in ("balloon", "backyard"):
            spec, edit = FILM[name], edits[name]
            first = next((s["name"] for s in edit.shots), None)
            notes = {k: (label, text.format(particles=particle_count(edit, k)))
                     for k, (label, text) in spec["notes"].items() if any(s["name"] == k for s in edit.shots)}
            parts.append(seg(f"{name}_card"))
            ground = backdrop(f"{clips[name]}.mp4", 0.5 if first else 0.0)
            still_segment(card(ground, [(spec["card"][0], 72, True, 1.0), (spec["card"][1], 32, False, 0.8)], type_),
                          3.0, parts[-1], tmp, rng)
            parts.append(seg(name))
            clip_segment(clips[name], notes, parts[-1], tmp, type_)
        if args.particles:
            which, shot = args.split.split(":")
            meta = load_meta(edits[which].sim)
            cfg = resolve(meta.get("render", {}))
            parts.append(seg("split"))
            split_segment(clips[which], args.particles, shot, cfg, particle_count(edits[which], shot), parts[-1],
                          tmp, type_)
        used = Library().used()
        sounds = ("Sounds: synthesised from the simulation" + ("; recordings (CC0) by " + ", ".join(
            sorted({RECORDINGS[k].user for k in used})) + " on Freesound" if used else ""))
        lines = [(line.format(author=args.author, sounds=sounds), 34 if k == 0 else 28, k == 0, 1.0 if k == 0 else 0.8)
                 for k, line in enumerate(FILM["credits"])]
        parts.append(seg("credits"))
        still_segment(card(Image.new("RGB", SIZE), lines, type_), 7.0, parts[-1], tmp, rng)
        out.parent.mkdir(parents=True, exist_ok=True)
        concat(parts, out)
    total = 5.0 + 2 * 3.0 + sum(e.length for e in edits.values()) + 7.0
    if args.particles:
        which, shot = args.split.split(":")
        total += next(s["duration"] for s in edits[which].shots if s["name"] == shot)
    print(f"film: {out} ({total:.1f} s)")
    (out.with_suffix(".json")).write_text(json.dumps({"parts": [p.name for p in parts], "sounds": used}))


if __name__ == "__main__":
    main()
