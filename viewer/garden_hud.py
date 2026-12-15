"""Mouse and keyboard hints, drawn as a cached transparent overlay."""

import sys
from pathlib import Path

import moderngl as gl
import pygame as pg
import pygame.freetype as ft

from scenes.backyard import READY_TILT

BUTTONS = [
    ("o", "浇水", "Pour"),
    ("f", "放鸭子", "Duck"),
    ("b", "水球", "Splash"),
    ("p", "剪洞", "Cut"),
    ("c", "松一角", "Corner"),
    ("u", "全松", "Unpin"),
    ("x", "清水", "Drain"),
    ("space", "暂停", "Pause"),
    ("r", "重置", "Reset"),
]
HINTS = {
    "can": (
        "拖动水壶移位，按住 O 浇水，Q / E 降低或抬高",
        "Drag the can to move it. Hold O to pour. Q / E changes height.",
    ),
    "duck": ("拖起鸭子，松手让它落入水里", "Pick up a duck and let it fall into the pool."),
    "cloth": ("拖动布面，或按住 P 移动鼠标剪开布料", "Lift the cloth or hold P and move to cut."),
    "water": ("拖起一捧水，松手看它落下", "Drag a handful of water and let go."),
    "cut": (
        "在布上点击或拖动剪洞，再点「剪洞」退出",
        "Click or drag across the cloth. Click Cut again to finish.",
    ),
    "empty": (
        "水用完了，按 X 清水补充，或按 R 重置",
        "Out of water. Press X to drain and refill, or R to reset.",
    ),
    "pour": ("正在浇水，可以拖动水壶改变落点", "Pouring. Drag the can to steer the stream."),
    "view": ("1 俯视    2 侧视    3 特写    0 初始视角", "1 Overhead    2 Side    3 Close-up    0 Original"),
    "pause": ("已暂停，按空格继续", "Paused. Press Space to resume."),
    "default": (
        "按住 O 浇水   /   拖空白处旋转，滚轮缩放",
        "Hold O to pour. Drag the background to orbit, scroll to zoom.",
    ),
    "release": ("按 R 恢复吊床，换一种玩法", "Press R to pin the hammock again."),
}
INK = "#103f40"
AQUA = "#89f1d3"
WHITE = "#fcfffa"


def cjk_font():
    if sys.platform == "darwin":
        matches = Path("/System/Library/AssetsV2").glob("com_apple_MobileAsset_Font*/**/PingFang.ttc")
        return next(matches, None)
    return None


class Hud:
    def __init__(self, ctx, size):
        ft.init()
        self.ctx, self.size = ctx, size
        self.face = cjk_font()
        self.fonts = {}
        self.en = self.face is None
        self.visible = True
        self.key = None
        self.replay = None  # optional (caption, highlighted shortcut, show above) for replay
        self.stats = (0.0, 0.0)
        self.step = 0
        self.program = ctx.program(
            vertex_shader="""#version 330
            out vec2 uv;
            void main() {
                vec2 v=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);
                uv=vec2(v.x,1.-v.y);
                gl_Position=vec4(v*2.-1.,0.,1.);
            }
        """,
            fragment_shader="""#version 330
            uniform sampler2D hud;
            in vec2 uv;
            out vec4 frag;
            void main() { frag=texture(hud,uv); }
        """,
        )
        self.quad = ctx.vertex_array(self.program, [])
        self.image = ctx.texture(size, 4)
        width, height = size
        self.scale = min(width / 1250, height / 760, 1.55)
        self.boxes = {}
        total = sum(119 if k == "space" else 99 for k, _, _ in BUTTONS)
        x = (width / self.scale - total) * 0.5
        for k, _, _ in BUTTONS:
            w = 119 if k == "space" else 99
            self.boxes[k] = self.rect(x, height / self.scale - 70, w - 4, 44)
            x += w
        right, bottom = width / self.scale - 22, height / self.scale - 18
        self.boxes["view"] = self.rect(right - 125, bottom - 34, 125, 34)
        self.boxes["v"] = self.rect(right - 125, bottom - 61, 68, 24)
        self.boxes["0"] = self.rect(right - 57, bottom - 61, 57, 24)

    def font(self, size, heavy, chinese):
        px = round(size * self.scale)
        key = px, heavy, chinese
        if key not in self.fonts:
            if chinese and self.face:
                self.fonts[key] = ft.Font(str(self.face), px, font_index=11 if heavy else 7)
            else:
                self.fonts[key] = ft.SysFont("helveticaneue,dejavusans,arial", px, bold=heavy)
        return self.fonts[key]

    def rect(self, *coords):
        return pg.Rect(*(round(x * self.scale) for x in coords))

    def label(self, surf, pos, text, size, color, bold=False, align="center"):
        font = self.font(size, bold, not text.isascii())
        b = font.get_rect(text)
        setattr(b, align, tuple(round(x) for x in pos))
        font.render_to(surf, b.topleft, text, pg.Color(color))

    def hit(self, pos):
        return next((k for k, b in self.boxes.items() if b.collidepoint(pos)), None) if self.visible else None

    def draw(self, game, cam, pos, hovered, paused, fps, ms, raw, cut_mode):
        if not self.visible:
            return
        w, h = self.size
        s = self.scale
        hot = self.hit(pos)
        pouring = game.can.latched or game.can.angle > READY_TILT + 1
        hint = (game.drag or {}).get("kind", hovered[0]) or "default"
        if pouring:
            hint = "pour"
        if not game.corner.any():
            hint = "release"
        if cut_mode:
            hint = "cut"
        if game.litres_left < 0.03:
            hint = "empty"
        if paused:
            hint = "pause"
        if hot in ("view", "0"):
            hint = "view"
        self.step += 1
        if self.step % 14 == 1:
            self.stats = round(fps), round(ms)
        live = self.stats if self.replay is None else None
        line, active_key, above = self.replay or (HINTS[hint][int(self.en)], None, False)
        key = (
            self.replay,
            self.en,
            hint,
            hot,
            paused,
            raw,
            cut_mode,
            pouring,
            round(game.litres_left, 1),
            live,
            game.world.n // 100,
        )
        if key != self.key:
            self.key = key
            layer = pg.Surface(self.size, pg.SRCALPHA)

            def panel(b, col, radius=15):
                pg.draw.rect(layer, col, b, border_radius=round(radius * s))

            def text(x, y, t, size=14, col=WHITE, bold=False, align="midleft"):
                self.label(layer, (x * s, y * s), t, size, col, bold, align)

            # Top corners leave the moving spout clear.
            panel(self.rect(22, 20, 213, 62), (10, 45, 46, 224))
            x0, y0 = round(s * 53), round(s * 52)
            pg.draw.circle(layer, AQUA, (x0, y0 + 3), round(s * 12))
            pg.draw.polygon(
                layer,
                AQUA,
                [
                    (x0 - round(10.8 * s), y0 - round(2 * s)),
                    (x0, y0 - round(17 * s)),
                    (x0 + round(10.8 * s), y0 - round(2 * s)),
                ],
            )
            pg.draw.circle(layer, INK, (x0 - round(4 * s), y0 + round(4 * s)), round(s * 2))
            text(78, 41, "Water Garden", 19, WHITE, True)
            if live is None:
                status = "INPUT REPLAY" if self.en else "操作回放"
                text(79, 64, f"{status}    {game.world.n / 1000:.1f}k", 12, AQUA, True)
            else:
                text(79, 64, f"{live[0]} FPS    {game.world.n / 1000:.1f}k    {live[1]} ms", 12, AQUA)
            x = w / s - 245
            panel(self.rect(x, 20, 223, 62), (10, 45, 46, 224))
            text(x + 16, 40, "Water" if self.en else "剩余水量", 13, WHITE, True)
            text(x + 207, 40, f"{game.litres_left:.1f} L", 14, AQUA, True, "midright")
            panel(self.rect(x + 16, 58, 191, 6), "#47736f", 4)
            frac = (game.world.capacity - game.world.n) / (game.world.capacity - game.first)
            if frac > 0.002:
                panel(self.rect(x + 16, 58, 191 * frac, 6), AQUA, 4)
            bar = self.boxes["o"].union(self.boxes["r"]).inflate(round(16 * s), round(16 * s))
            panel(bar.move(0, round(3 * s)), (10, 23, 22, 70), 19)
            panel(bar, (11, 44, 44, 237), 19)
            for k, cn, en in BUTTONS:
                b = self.boxes[k]
                on = (
                    k == active_key
                    or (k == "o" and pouring)
                    or (k == "p" and cut_mode)
                    or (k == "space" and paused)
                )
                panel(b, AQUA if on else "#38756f" if hot == k else "#235755" if k == "o" else "#143f40", 11)
                cap = b.copy()
                cap.width = round((45 if k == "space" else 24) * s)
                cap.height = round(24 * s)
                cap.left += round(9 * s)
                cap.centery = b.centery
                panel(cap, "#126152" if on else "#35605e", 6)
                self.label(layer, cap.center, k.upper(), 10 if k == "space" else 13, WHITE, True)
                title = en if self.en else cn
                if k == "space" and paused:
                    title = "Play" if self.en else "继续"
                if k == "o" and pouring:
                    title = "Stop" if self.en else "停水"
                self.label(
                    layer, ((cap.right + b.right) / 2, b.centery), title, 13.5, INK if on else WHITE, True
                )
            emphasis = self.replay is not None
            size = 17 if emphasis else 14
            hint_width = self.font(size, emphasis, not line.isascii()).get_rect(line).width / s + 46
            y = (30 if above else h / s - 129) if emphasis else h / s - 122
            b = self.rect((w / s - hint_width) * 0.5, y, hint_width, 41 if emphasis else 34)
            panel(b, (9, 42, 43, 221), 17)
            self.label(layer, b.center, line, size, WHITE, emphasis)
            text(24, h / s - 46, "H  Hide" if self.en else "H  隐藏", 13, WHITE, True)
            text(
                24,
                h / s - 25,
                "Tab  中文" if self.en and self.face else "Tab  EN" if self.face else "Esc  Exit",
                12,
                WHITE,
                True,
            )
            mode = ("Surface" if self.en else "水面") if raw else ("Particles" if self.en else "粒子")
            for key_code, label in (("v", "V  " + mode), ("0", "0  Reset" if self.en else "0  还原")):
                self.label(
                    layer, self.boxes[key_code].center, label, 12, AQUA if hot == key_code else WHITE, True
                )
            view = self.boxes["view"]
            panel(view, AQUA if hot == "view" else (11, 55, 54, 235), 12)
            self.label(
                layer,
                view.center,
                "Switch view" if self.en else "切换视角",
                14,
                INK if hot == "view" else WHITE,
                True,
            )
            self.image.write(pg.image.tobytes(layer, "RGBA"))
        self.ctx.enable(gl.BLEND)
        self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        self.image.use(0)
        self.quad.render(vertices=3)
        self.ctx.disable(gl.BLEND)
