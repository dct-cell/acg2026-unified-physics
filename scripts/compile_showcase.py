"""Join five whole clips into the 45-second showcase film, with the materials named in the lower left corner.

    python scripts/compile_showcase.py --out renders/showcase.mp4

Every clip is shown from its first to its last frame at the speed it was rendered at; short dissolves join them.
The backyard and the buoyancy tank come from experiments/reproduce_final.sh, the other three from
experiments/oral_pairs.sh. The published film uses Source Sans 3 Semibold for the captions (--font).
"""

import argparse
import sys
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_video import ffmpeg  # noqa: E402

FPS, SIZE, FADE = 30, (1920, 1080), 0.3
FLUID, CLOTH, RIGID = ("Fluid", "#1F6AA5"), ("Cloth", "#B83227"), ("Rigid", "#C08A12")
SCENES = [  # directory (an argument), clip, materials
    ("final", "backyard", (FLUID, CLOTH, RIGID)),
    ("pairs", "knockdown_c", (RIGID, RIGID)),
    ("final", "buoyancy", (FLUID, RIGID)),
    ("pairs", "drape_b", (RIGID, CLOTH)),
    ("pairs", "sheets_b", (CLOTH, CLOTH)),
]


def seconds(path):
    return imageio_ffmpeg.count_frames_and_secs(str(path))[1]


def starts(lengths):
    """When each clip begins in the film: every dissolve overlaps two clips by FADE seconds."""
    return [sum(lengths[:k]) - k * FADE for k in range(len(lengths))]


def mark(draw, name, colour, x, y, s):
    """A circle for fluid, a triangle for cloth and a diamond for rigid bodies, in an s x s box."""
    if name == "Fluid":
        draw.ellipse((x, y, x + s, y + s), fill=colour)
    elif name == "Cloth":
        draw.polygon([(x + s / 2, y), (x + s, y + s), (x, y + s)], fill=colour)
    else:
        c, r = s / 2, 0.59 * s
        draw.polygon([(x + c, y + c - r), (x + c + r, y + c), (x + c, y + c + r), (x + c - r, y + c)], fill=colour)


def caption(materials, font):
    """A transparent frame with the materials on a white label. Drawn at twice the size for smooth edges."""
    k = 2
    face = ImageFont.truetype(font, 44 * k)
    img = Image.new("RGBA", (SIZE[0] * k, SIZE[1] * k), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    s, gap, link = 27 * k, 14 * k, 72 * k
    width = sum(s + gap + draw.textlength(name, font=face) for name, _ in materials) + link * (len(materials) - 1)
    left, bottom, height, pad = 64 * k, (SIZE[1] - 60) * k, 80 * k, 26 * k
    draw.rectangle((left, bottom - height, left + width + 2 * pad, bottom), fill="white")
    x, mid = left + pad, bottom - height / 2
    for i, (name, colour) in enumerate(materials):
        if i:  # a double arrow: the coupling acts on both sides
            a, b, h = x + 18 * k, x + link - 18 * k, 7 * k
            draw.line((a, mid, b, mid), fill="#5B6670", width=2 * k)
            for tip, d in ((a, h), (b, -h)):
                draw.line([(tip + d, mid - h), (tip, mid), (tip + d, mid + h)], fill="#5B6670", width=2 * k)
            x += link
        mark(draw, name, colour, x, mid - s / 2, s)
        draw.text((x + s + gap, mid), name, font=face, fill="black", anchor="lm")
        x += s + gap + draw.textlength(name, font=face)
    return img.resize(SIZE, Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--final", default="renders/final", help="directory of backyard.mp4 and buoyancy.mp4")
    ap.add_argument("--pairs", default="renders/oral_pairs", help="directory of the clips made by oral_pairs.sh")
    ap.add_argument("--font", default=None, help="a .ttf for the captions")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.font is None:
        import matplotlib.font_manager as fm

        args.font = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))
    clips = [Path(getattr(args, folder)) / f"{name}.mp4" for folder, name, _ in SCENES]
    missing = [str(c) for c in clips if not c.is_file()]
    if missing:
        sys.exit("Missing clips: " + ", ".join(missing))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    begin = starts([seconds(c) for c in clips])
    n = len(clips)
    with tempfile.TemporaryDirectory() as tmp:
        labels = []
        for k, (*_, materials) in enumerate(SCENES):
            labels.append(Path(tmp) / f"{k}.png")
            caption(materials, args.font).save(labels[-1])
        chain = [f"[{k}:v]scale={SIZE[0]}:{SIZE[1]},fps={FPS},setsar=1[c{k}];"
                 f"[c{k}][{n + k}:v]overlay=0:0,format=yuv420p[s{k}]" for k in range(n)]
        last = "s0"
        for k in range(1, n):
            chain.append(f"[{last}][s{k}]xfade=transition=fade:duration={FADE}:offset={begin[k]:.4f}[x{k}]")
            last = f"x{k}"
        ffmpeg([a for f in clips + labels for a in ("-i", f)]
               + ["-filter_complex", ";".join(chain), "-map", f"[{last}]", "-an", "-c:v", "libx264", "-preset", "slow",
                  "-crf", args.crf, "-pix_fmt", "yuv420p", "-r", FPS, "-movflags", "+faststart", out])
    print(f"{out}: {seconds(out):.1f} s")


if __name__ == "__main__":
    main()
