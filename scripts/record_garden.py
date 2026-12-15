"""Capture a Water Garden input replay from its own framebuffer, without desktop access.

Use the same event handlers as the interactive viewer. All poses, water and contacts
come from the running simulation. No screen capture, microphone or input hooks.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import imageio_ffmpeg
import moderngl as gl
import numpy as np
import pygame as pg

from acgsim import ti_setup
from scripts.play import Play
from viewer.garden import Garden

FPS = 30
COUNT = 930

# The times describe input frames. Labels identify the controls visible in that part of the take.
CUES = [
    (0, "o", "按住 O，拖动水壶浇水", "Hold O and drag the watering can"),
    (135, "", "把小鸭子从木桩上拖进水里", "Drag a duck off its perch"),
    (232, "f", "按 F，让另外两只也跳进来", "Press F to drop in the other ducks"),
    (315, "b", "按 B，往鸭子旁边扔水球", "Press B to drop a ball of water"),
    (429, "", "拖起吊床一侧，看看水往哪儿流", "Lift one edge and watch the water shift"),
    (507, "v", "按 V，切换到水粒子", "Press V to reveal the particles"),
    (563, "p", "按住 P，在布底剪个洞", "Hold P to cut a hole in the cloth"),
    (609, "", "转到侧面，看看水从哪里流出", "Orbit to see the water drain"),
    (690, "b", "再扔水球，留意洞口下方", "Drop water through the hole"),
    (757, "c", "按 C，松开吊床一角", "Press C to release one corner"),
    (826, "u", "按 U，放开整张吊床", "Press U to release the hammock"),
    (895, "r", "按 R，重新开始", "Press R to start again"),
]


class Pointer:
    """Draw the replay pointer at the exact location delivered to the picking ray."""

    def __init__(self, ctx, hud):
        self.ctx = ctx
        self.hud = hud
        self.side = round(96 * hud.scale)
        self.tex = ctx.texture((self.side, self.side), 4)
        self.last = (-1, False)

    def draw(self, pos, held, age):
        age = min(age, 15)
        if self.last != (age, held):
            self.last = (age, held)
            side = self.side
            buf = pg.Surface((side * 2, side * 2), pg.SRCALPHA)
            k = 2 * self.hud.scale
            if held or age < 15:
                radius = 14 if held else 10 + age * 1.4
                alpha = 230 if held else round((15 - age) * 15)
                pg.draw.circle(
                    buf, (0, 32, 38, alpha // 2), (side, side), round(radius * k) + 2, round(k * 3.2)
                )
                pg.draw.circle(buf, (255, 220, 93, alpha), (side, side), round(radius * k), round(k * 2))
            poly = [(0, 0), (1, 24), (7, 18), (12, 28), (17, 25), (12, 16), (21, 16)]
            pts = [(round(side + x * k), round(side + y * k)) for x, y in poly]
            pg.draw.polygon(buf, "#ffdb62" if held else "#ffffff", pts)
            pg.draw.lines(buf, "#092e36", True, pts, round(1.75 * k))
            self.tex.write(pg.image.tobytes(pg.transform.smoothscale(buf, (side, side)), "RGBA"))
        self.ctx.enable(gl.BLEND)
        self.tex.use(0)
        view = self.ctx.viewport
        self.ctx.viewport = (
            int(pos[0]) - self.side // 2,
            view[3] - int(pos[1]) - self.side // 2,
            self.side,
            self.side,
        )
        self.hud.quad.render(vertices=3)
        self.ctx.viewport = view
        self.ctx.disable(gl.BLEND)


class Replay:
    def __init__(self, play):
        self.play = play
        self.size = np.array(play.hud.size)
        self.pointer = Pointer(play.hud.ctx, play.hud)
        self.dx = self.size[0] / 1920.0
        self.pos = np.array([0.70, 0.36]) * self.size
        self.pulse = -100
        self.button = None
        self.path = None
        self.ball_count = 0

    def move(self, f, stop, to):
        self.path = (f, stop, self.pos.copy(), np.array(to))

    def mouse(self, f, btn, down):
        self.button = btn if down else None
        if down:
            self.pulse = f
        e = pg.event.Event(pg.MOUSEBUTTONDOWN if down else pg.MOUSEBUTTONUP, button=btn, pos=tuple(self.pos))
        self.play.event(e)

    def key(self, f, key, down=True):
        if down:
            self.pulse = f
        self.play.event(
            pg.event.Event(pg.KEYDOWN if down else pg.KEYUP, key=pg.key.key_code(key), pos=tuple(self.pos))
        )

    def tick(self, f):
        p = self.play
        g = p.game
        pixel = p.cam.screen

        def go(stop, *point):
            self.move(f, stop, pixel(point))

        def offset(stop, x, y):
            self.move(f, stop, self.pos + self.dx * np.array([x, y]))

        def tap(key):
            self.key(f, key)
            self.key(f, key, False)

        if self.path:
            start, end, a, b = self.path
            u = min(1.0, (f - start) / (end - start))
            loc = np.rint(a + (b - a) * u * u * (3 - 2 * u)).astype(int)
            delta = loc - self.pos
            self.pos = loc
            p.event(
                pg.event.Event(
                    pg.MOUSEMOTION,
                    pos=tuple(loc),
                    rel=tuple(delta),
                    buttons=(self.button == 1, 0, self.button == 3),
                )
            )
            if f == end:
                self.path = None

        if f == 0:
            self.move(f, 19, pixel(g.can.grip) + [0, self.size[1] * 0.052])
        if f == 20:
            self.mouse(f, 1, True)
            assert g.drag and g.drag["kind"] == "can"
            self.key(f, "o")
        if f == 41:
            offset(83, -172, -16)
        if f == 83:
            offset(127, 240, 42)
        if f == 130:
            self.mouse(f, 1, False)
        if f == 131:
            self.move(f, 158, pixel(g.centres[0]))
        if f == 159:
            self.mouse(f, 1, True)
            assert g.drag and g.drag["kind"] == "duck"
            go(214, -0.12, 0.06, 0.42)
        if f == 176:
            self.key(f, "o", False)
        if f == 222:
            self.mouse(f, 1, False)
        if f == 226:
            go(251, 0.15, 0.07, 0.42)
        if f == 252:
            tap("f")
        if f == 255:
            go(286, -0.042, -0.095, 0.42)
        if f == 287:
            tap("f")
        if f == 292:
            self.mouse(f, 3, True)
            offset(312, 23, 30)
        if f == 313:
            self.mouse(f, 3, False)
        if 296 <= f <= 313:
            p.event(pg.event.Event(pg.MOUSEWHEEL, x=0, y=0, precise_y=0.145, precise_x=0.0))
        if f == 315:
            go(333, 0.164, -0.025, 0.42)
        if f == 340:
            go(365, -0.133, 0.01, 0.42)
        if f == 373:
            go(399, 0.012, -0.09, 0.42)
        if f in (335, 368, 402, 700, 730):
            n = g.world.n
            tap("b")
            assert g.world.n > n, "no water ball"
            self.ball_count += 1
        if f == 428:
            self.move(f, 450, pixel(g.x[14 * int(np.sqrt(g.ncloth)) + 43]))
        if f == 451:
            self.mouse(f, 1, True)
            assert g.drag and g.drag["kind"] == "cloth"
            offset(478, -44, -153)
        if f == 485:
            self.mouse(f, 1, False)
        if f == 488:
            offset(515, -106, 40)
        if f in (509, 553):
            tap("v")
        if f == 557:
            self.move(f, 581, pixel(g.x[g.ncloth // 2]) - [self.dx * 21, 0])
        if f == 582:
            self.key(f, "p")
            offset(594, 45, 5)
        if f == 595:
            self.key(f, "p", False)
        if f == 598:
            offset(608, 185, -80)
        if f == 609:
            self.mouse(f, 3, True)
            offset(646, 51, -120)
        if 609 <= f < 646:
            p.event(pg.event.Event(pg.MOUSEWHEEL, x=0, y=0, precise_y=-0.065, precise_x=0.0))
        if f == 647:
            self.mouse(f, 3, False)
        if f == 671:
            go(697, -0.05, 0.04, 0.42)
        if f == 704:
            go(727, 0.095, 0.07, 0.42)
        if f == 734:
            self.move(f, 765, pixel(g.x[g.ncloth // 2]) + [self.size[0] * 0.20, self.size[1] * 0.018])
        if f == 768:
            tap("c")
        if f == 791:
            self.mouse(f, 3, True)
            offset(821, -67, 42)
        if f == 822:
            self.mouse(f, 3, False)
        if f == 835:
            tap("u")
        if f == 860:
            self.move(f, 903, p.hud.boxes["r"].center)
        if f == 904:
            self.mouse(f, 1, True)
        if f == 909:
            self.mouse(f, 1, False)
        if f == 910:
            self.move(f, 929, self.size * [0.70, 0.36])

        _, key, zh, en = next(q for q in reversed(CUES) if q[0] <= f)
        p.hud.replay = (en if p.hud.en else zh, key, 609 <= f < 895)
        p.frame(self.pos, 1 / FPS, 0)
        self.pointer.draw(self.pos, self.button is not None or "p" in p.pressed, f - self.pulse)
        if not np.isfinite(g.x).all():
            raise RuntimeError("nonfinite particle position")
        if f in (225, 416, 596, 670, 770, 854, 929):
            print(
                f"{f:4d}: {len(g.water)} particles in view, {sum(g.water[:, 2] < 0.09)} below, {len(g.mesh_faces)} triangles, {g.corner.sum()} pins",
                flush=True,
            )
            if f == 416:
                assert not g.parked.any()
            if f == 596:
                assert len(g.mesh_faces) < len(g.faces)
            if f == 670:
                assert (g.water[:, 2] < 0.09).sum() > 80
            if f == 770:
                assert g.corner.sum() == 3
            if f == 854:
                assert not g.corner.any()
            if f == 929:
                assert len(g.water) == 0 and g.parked.all() and self.ball_count == 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--english", action="store_true")
    parser.add_argument("--width", type=int, choices=[960, 1280, 1920], default=1920)
    args = parser.parse_args()
    size = (args.width, args.width * 9 // 16)
    out = args.out
    tmp = out.with_suffix(".partial.mp4")
    if out.exists() or tmp.exists():
        raise SystemExit("Choose a new output name")
    out.parent.mkdir(parents=True, exist_ok=True)
    ti_setup.init("gpu")
    game = Garden()
    pg.display.init()
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 4 if sys.platform == "darwin" else 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 1 if sys.platform == "darwin" else 3)
    pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
    pg.display.set_mode(size, pg.OPENGL | pg.DOUBLEBUF | pg.HIDDEN)
    ctx = gl.create_context(require=330)
    assert ctx.screen.size == size, ctx.screen.size
    play = Play(ctx, size, game, args.english)
    demo = Replay(play)
    encoder = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        f"{size[0]}x{size[1]}",
        "-pixel_format",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-vf",
        "vflip",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-threads",
        "6",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(encoder, stdin=subprocess.PIPE) as proc:
        try:
            for f in range(COUNT):
                pg.event.pump()
                demo.tick(f)
                proc.stdin.write(ctx.screen.read(components=3, alignment=1))
                pg.display.flip()
        finally:
            proc.stdin.close()
            pg.quit()
        if proc.wait():
            raise RuntimeError("MP4 encoding failed")
    tmp.rename(out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
