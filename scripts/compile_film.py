"""The compilation (60-120 s): a title, the clips with what couples to what written in, shots
as the simulation side by side with their render, a grid of runs of one scene, and credits.

    python scripts/compile_film.py --balloon renders/balloon_final --backyard renders/backyard_final \
        --particles renders/balloon_particles --split balloon:impact --author "Your Name" \
        --out renders/film.mp4
    # more clips after those two, a split screen of one of them, and a 2x2 grid of four runs:
        --clip dam_obstacles=renders/r7/dam_obstacles --extra-split dam_obstacles:collapse=renders/r7/dam_particles \
        --grid viscosity=renders/r7/viscosity_water,renders/r7/viscosity_syrup,...

The clips are what make_video.py --shots makes: <clip>.mp4, <clip>.edit.json and the
frames of every shot in <clip>/<shot>/; FILM below has a card and notes for each by name. A split
screen (shown after its clip) needs the same shot rendered as particles:
    python scripts/make_video.py out/balloon --shots impact --look experiments/looks/particles.json \
        --res 1920 1080 --samples 128 --gpus 8 --out renders/balloon_particles
The grid's runs have one shot each, with the same frames (FILM's "panels" label them).
FILM below holds the words (cards, notes, credits); --font takes a font with CJK glyphs for other
languages (the default, DejaVu Sans, comes with matplotlib).
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acgsim.export import frame_files, load_meta, npz_shape  # noqa: E402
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
            "peel": ("CLOTH → FLUID", "The stretched rubber snaps back faster than the water can fall."),
            "fall": ("FLUID", "{particles} water particles in one position-based solver."),
            "impact": ("FLUID ↔ FLUID", "Crater, crown and rebound jet: the ball meets the tub at 4.8 m/s."),
            "jet": ("FLUID → SOLID", "A Worthington jet 26 cm tall; the wood is wet where the water has been."),
            "settle": ("FLUID", "The jet falls back. Waves cross the tub at 1.2 m/s and reflect off its wall."),
            "calm": ("FLUID", "Four times slower than before, and the surface comes back to rest."),
        },
    },
    "backyard": {
        "card": ("Backyard", "a watering can, a hammock and three rubber ducks"),
        "notes": {
            "opening": ("FLUID → CLOTH", "17 litres: the water's weight stretches the canvas."),
            "ducks": ("RIGID ↔ FLUID", "Shape-matched ducks drop in, splash and float."),
            "pour": ("FLUID", "Jets from the rose's holes fan out as the can is tipped."),
            "slip": ("CLOTH → FLUID, RIGID", "A corner slips off its post: the hammock tips and spills."),
            "aftermath": ("FLUID → RIGID", "The water washes the ducks out onto the deck."),
        },
    },
    "dam_obstacles": {
        "card": ("Dam break", "a column of water against a granite pillar, toy blocks and two ducks"),
        "notes": {
            "collapse": ("FLUID ↔ RIGID", "The wave splits around the anchored pillar, topples the stack, lifts the ducks."),
            "slosh": ("RIGID ↔ RIGID", "Blocks and ducks knock into each other and ride the slosh."),
        },
    },
    "dam_replay": {
        "card": ("Once more, half the speed", "the first 1.4 seconds, stretched over five"),
        "notes": {"replay": ("FLUID ↔ RIGID", "4x slower: the wave reaches the pillar, the stack and the ducks.")},
    },
    "buoyancy": {
        "card": ("Buoyancy", "eight bodies from 120 to 7800 kg/m³ dropped into water"),
        "notes": {
            "drops": ("RIGID ↔ FLUID", "Foam, a duck, pine, ice, plastic, brick, steel: nothing about floating is scripted."),
            "waterline": ("ARCHIMEDES", "The lighter a body, the higher it rides; the denser than water sink."),
        },
    },
    "trampoline": {
        "card": ("Taut canvas", "three litres of water dropped onto a stretched sheet"),
        "notes": {
            "impact": ("FLUID ↔ CLOTH", "The ball bursts on the canvas; the sheet gives and springs back."),
            "settle": ("FLUID → CLOTH", "The water runs off its edges; what the dip holds sloshes and settles."),
        },
    },
    "viscosity": {
        "card": ("Viscosity", "a duck of honey dropped into a glass tank"),
        "notes": {"drop": ("VISCOSITY", "Honey, ν = 3×10⁻² m²/s: 30 000 times water's. It slumps for seconds.")},
        "panels": ["Water", "Syrup  ·  ν = 3×10⁻³ m²/s", "Honey  ·  ν = 3×10⁻² m²/s", "Slime  ·  ν = 6×10⁻² m²/s"],
    },
    "split": ("SIMULATION", "RENDER  ·  Blender Cycles"),
    "credits": ["Simulation and rendering: {author}", "Taichi  ·  Blender Cycles  ·  NumPy and SciPy",
                "Models, textures and skies: Poly Haven (CC0)", "ACG 2026"],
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


# ------------------------------------------------------------------------------------------ segments
ENCODE = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS)]


def fades(seconds, fade=0.5):
    return f"fade=t=in:st=0:d={fade},fade=t=out:st={seconds - fade:.3f}:d={fade}"


def still_segment(img, seconds, target, tmp):
    png = Path(tmp) / f"{target.stem}.png"
    img.save(png)
    ffmpeg(["-loop", "1", "-t", f"{seconds:.3f}", "-framerate", FPS, "-i", png,
            "-vf", f"{fades(seconds)},format=yuv420p", *ENCODE, target])


def clip_segment(clip, notes, target, tmp, type_, drop=0.0):
    """A clip with its notes, each over its shot (faded in and out), the whole faded at both ends.
    `drop`: seconds cut from its end, for a tail the compilation does not need (the clip itself and
    any split screen of it are untouched)."""
    edit = Edit.read(Path(f"{clip}.edit.json"))
    length = edit.length - drop
    if length < 1.0:
        raise SystemExit(f"{clip}: dropping {drop} s of {edit.length:.1f} s leaves nothing")
    video = Path(f"{clip}.mp4")
    inputs, last = ["-i", video], "[base]"
    chain = [f"[0:v]scale={SIZE[0]}:{SIZE[1]}:flags=lanczos,setsar=1[base]"]  # previews are rendered smaller
    k = 0
    for shot in edit.shots:
        a = shot["start"] + (shot["fade"] or 0.0) + 0.3
        b = min(shot["start"] + shot["duration"], length) - 0.3
        if shot["name"] not in notes or b - a < 0.9:  # no room for a note that fades in and out
            continue
        k += 1
        png = Path(tmp) / f"{Path(clip).name}_{shot['name']}.png"
        note(*notes[shot["name"]], type_).save(png)
        inputs += ["-loop", "1", "-t", f"{length:.3f}", "-i", png]
        chain.append(f"[{k}:v]format=rgba,fade=t=in:st={a:.3f}:d=0.4:alpha=1,"
                     f"fade=t=out:st={b - 0.4:.3f}:d=0.4:alpha=1[n{k}]")
        chain.append(f"{last}[n{k}]overlay=x=80:y=H-h-80:enable='between(t,{a:.3f},{b:.3f})'[v{k}]")
        last = f"[v{k}]"
    chain.append(f"{last}{fades(length)},format=yuv420p[out]")
    ffmpeg([*inputs, "-filter_complex", ";".join(chain), "-map", "[out]", "-t", f"{length:.3f}", *ENCODE, target])
    return length


def split_segment(clip, particles, shot_name, cfg, n_particles, target, tmp, type_, sweep=(0.72, 0.32)):
    """One shot as the simulation (particles, left) and as rendered (right); the divider sweeps from
    `sweep[0]` to `sweep[1]` of the width over the shot, so it ends as the render. Graded as the shot
    was (the edit records it; else the scene's grade)."""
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
        x = int(SIZE[0] * (sweep[0] + (sweep[1] - sweep[0]) * (u * u * (3 - 2 * u))))  # smoothstep across
        img = ren.copy()
        img.paste(sim.crop((0, 0, x, SIZE[1])), (0, 0))
        ImageDraw.Draw(img).rectangle((x - 2, 0, x + 1, SIZE[1]), fill=(255, 255, 255))
        img = Image.alpha_composite(img.convert("RGBA"), labels).convert("RGB")
        img.save(seq / f"{k:05d}.png")
    seconds = len(frames) / FPS
    looks = [f for f in grade_filters(grade) if not f.startswith("format=")]
    ffmpeg(["-framerate", FPS, "-i", seq / "%05d.png", "-vf", ",".join([*looks, fades(seconds), "format=yuv420p"]),
            "-t", f"{seconds:.3f}", *ENCODE, target])


def grid_segment(clips, labels, target, tmp, type_):
    """Runs of one scene in a 2x2 grid over their one shot (the same frames in each), each labelled."""
    edits = [Edit.read(Path(f"{c}.edit.json")) for c in clips]
    shot = edits[0].shots[0]
    for clip, edit in zip(clips, edits):
        missing = [f for f in shot["frames"] if not (Path(clip) / shot["name"] / f"{f:05d}.png").exists()]
        if missing or edit.shots[0]["frames"] != shot["frames"]:
            raise SystemExit(f"{clip}/{shot['name']} does not have the frames of {clips[0]}/{shot['name']}")
    half = (SIZE[0] // 2, SIZE[1] // 2)
    face = type_.face(30, bold=True)
    overlay = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for i, label in enumerate(labels):
        x, y = (i % 2) * half[0] + 28, (i // 2) * half[1] + 24
        w = draw.textlength(label, font=face)
        draw.rounded_rectangle((x - 14, y - 8, x + w + 14, y + 44), radius=10, fill=(0, 0, 0, 120))
        draw.text((x, y), label, font=face, fill=(255, 255, 255, 240))
    draw.rectangle((half[0] - 1, 0, half[0] + 1, SIZE[1]), fill=(255, 255, 255, 255))
    draw.rectangle((0, half[1] - 1, SIZE[0], half[1] + 1), fill=(255, 255, 255, 255))
    seq = Path(tmp) / "grid"
    seq.mkdir()
    for k, f in enumerate(shot["frames"]):
        img = Image.new("RGB", SIZE)
        for i, clip in enumerate(clips):
            panel = Image.open(Path(clip) / shot["name"] / f"{f:05d}.png").convert("RGB").resize(half, Image.LANCZOS)
            img.paste(panel, ((i % 2) * half[0], (i // 2) * half[1]))
        Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB").save(seq / f"{k:05d}.png")
    seconds = len(shot["frames"]) / FPS
    ffmpeg(["-framerate", FPS, "-i", seq / "%05d.png", "-vf", f"{fades(seconds)},format=yuv420p",
            "-t", f"{seconds:.3f}", *ENCODE, target])
    return seconds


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
    ap.add_argument("--clip", action="append", default=[], help="name=clip: one more clip, after the others")
    ap.add_argument("--extra-split", action="append", default=[],
                    help="name:shot=directory: one more split screen (the shot rendered as particles)")
    ap.add_argument("--grid", default=None, help="name=clip,clip,clip,clip: four runs of one scene in a grid")
    ap.add_argument("--shorten", action="append", default=[],
                    help="name=seconds: cut that long off the end of a clip, here only (its own file "
                         "and its split screen keep it)")
    ap.add_argument("--author", default="Your Name")
    ap.add_argument("--font", default=None, help="a .ttf/.ttc for the words (e.g. one with CJK glyphs)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    type_ = Type(args.font)
    clips = {"balloon": Path(args.balloon.removesuffix(".mp4")), "backyard": Path(args.backyard.removesuffix(".mp4"))}
    for spec in args.clip:
        name, path = spec.split("=", 1)
        clips[name] = Path(path.removesuffix(".mp4"))
    splits = {}  # clip name -> [(shot, particles directory)]
    if args.particles:
        which, shot = args.split.split(":")
        splits.setdefault(which, []).append((shot, args.particles))
    for spec in args.extra_split:
        key, path = spec.split("=", 1)
        which, shot = key.split(":")
        splits.setdefault(which, []).append((shot, path))
    shorten = {}
    for spec in args.shorten:
        name, seconds = spec.split("=", 1)
        shorten[name] = float(seconds)
    unknown = set(shorten) - set(clips)
    if unknown:
        raise SystemExit(f"--shorten names no clip: {sorted(unknown)}")
    edits = {k: Edit.read(Path(f"{c}.edit.json")) for k, c in clips.items()}
    out = Path(args.out)
    parts, total = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        seg = lambda name: Path(tmp) / f"{len(parts):02d}_{name}.mp4"  # noqa: E731

        def title_card(name, ground):
            nonlocal total
            parts.append(seg(f"{name}_card"))
            still_segment(card(ground, [(FILM[name]["card"][0], 72, True, 1.0), (FILM[name]["card"][1], 32, False, 0.8)],
                               type_), 3.0, parts[-1], tmp)
            total += 3.0

        title, subtitle = FILM["title"]
        ground = backdrop(f"{clips['balloon']}.mp4", edits["balloon"].length * 0.55)
        parts.append(seg("title"))
        still_segment(card(ground, [(title, 84, True, 1.0), (subtitle, 34, False, 0.85),
                                    (f"ACG 2026  ·  {args.author}", 30, False, 0.7)], type_), 5.0, parts[-1], tmp)
        total += 5.0
        for name in clips:
            spec, edit = FILM[name], edits[name]
            first = next((s["name"] for s in edit.shots), None)
            notes = {k: (label, text.format(particles=particle_count(edit, k)))
                     for k, (label, text) in spec["notes"].items() if any(s["name"] == k for s in edit.shots)}
            title_card(name, backdrop(f"{clips[name]}.mp4", min(0.5, 0.5 * edit.length) if first else 0.0))
            parts.append(seg(name))
            total += clip_segment(clips[name], notes, parts[-1], tmp, type_, drop=shorten.get(name, 0.0))
            for shot, particles in splits.get(name, []):
                cfg = resolve(load_meta(edit.sim).get("render", {}))
                parts.append(seg(f"{name}_split"))
                split_segment(clips[name], particles, shot, cfg, particle_count(edit, shot), parts[-1], tmp, type_)
                total += next(s["duration"] for s in edit.shots if s["name"] == shot)
        if args.grid:
            name, paths = args.grid.split("=", 1)
            runs = [Path(p.removesuffix(".mp4")) for p in paths.split(",")]
            title_card(name, backdrop(f"{runs[-1]}.mp4", 0.6 * Edit.read(Path(f"{runs[-1]}.edit.json")).length))
            parts.append(seg(name))
            total += grid_segment(runs, FILM[name]["panels"], parts[-1], tmp, type_)
        lines = [(line.format(author=args.author), 34 if k == 0 else 28, k == 0, 1.0 if k == 0 else 0.8)
                 for k, line in enumerate(FILM["credits"])]
        parts.append(seg("credits"))
        still_segment(card(Image.new("RGB", SIZE), lines, type_), 7.0, parts[-1], tmp)
        total += 7.0
        out.parent.mkdir(parents=True, exist_ok=True)
        concat(parts, out)
    print(f"film: {out} ({total:.1f} s)")
    (out.with_suffix(".json")).write_text(json.dumps({"parts": [p.name for p in parts]}))


if __name__ == "__main__":
    main()
