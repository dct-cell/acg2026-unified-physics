"""Play with the backyard on a local display. No offline rendering or recording.

.venv/bin/python scripts/play.py
.venv/bin/python scripts/play.py --res 1280 720 --english
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import moderngl as gl
import numpy as np
import pygame as pg

from acgsim import ti_setup
from viewer.garden import Camera, Garden, on_plane
from viewer.garden_draw import GardenRenderer
from viewer.garden_hud import Hud


class Play:
    def __init__(self, ctx, size, game, english=False):
        self.cam = Camera()
        self.cam.update(size)
        self.game = game
        self.render = GardenRenderer(ctx, game, size)
        self.hud = Hud(ctx, size)
        self.hud.en |= english
        self.paused = self.cutting = self.slicing = False
        self.orbit_button = None
        self.camera_taps = set()
        self.pressed = set()
        self.origin = None
        self.sim_ms = 0.0
        self.focused = True
        self.idle = True
        self.hand = None

    def aim(self, pos):
        if self.hud.hit(pos):
            return np.zeros(2)
        point = on_plane(self.cam.ray(pos), np.array([0, 0, 0.42]), np.array([0, 0, 1]))
        return np.zeros(2) if point is None else point[:2]

    def action(self, key, pos, button=False):
        game = self.game
        if key == "r":
            game.reset()
            self.cam.reset()
            self.cam.update(self.hud.size)
            self.paused = self.cutting = self.slicing = False
            self.orbit_button = None
            self.camera_taps.clear()
            self.pressed.clear()
            self.idle = True
            self.sim_ms = 0.0
        elif key in ("home", "0", "1", "2", "3", "view"):
            self.camera_taps.clear()
            preset = self.cam.preset + 1 if key == "view" else 0 if key == "home" else int(key)
            self.cam.reset(preset)
            self.cam.update(self.hud.size)
        elif key in ("a", "d", "w", "s", "left", "right", "up", "down"):
            # A key press and release can arrive in the same render interval.
            self.camera_taps.add(key)
        elif key == "tab" and self.hud.face:
            self.hud.en = not self.hud.en
        elif key == "h":
            self.hud.visible = not self.hud.visible
        elif key == "v":
            self.render.raw = not self.render.raw
        elif key == "space":
            self.paused = not self.paused
            game.release()
        elif key == "p" and button:
            self.cutting = not self.cutting
        elif key in ("f", "b", "p", "c", "u", "x", "o"):
            self.idle = False
            if key == "f":
                game.drop(self.aim(pos))
            elif key == "b":
                game.splash(self.aim(pos))
            elif key == "p":
                game.cut(self.cam.ray(pos))
            elif key in ("c", "u"):
                game.unpin(key == "u")
            elif key == "x":
                game.drain()
            elif key == "o":
                game.can.latched = not game.can.latched if button else False

    def event(self, e):
        game = self.game
        if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
            return False
        if e.type in (pg.WINDOWFOCUSLOST, pg.WINDOWMINIMIZED):
            self.focused = False
            self.pressed.clear()
            self.orbit_button = None
            self.camera_taps.clear()
            self.slicing = False
            game.release()
            game.can.latched = False
        elif e.type in (pg.WINDOWFOCUSGAINED, pg.WINDOWRESTORED):
            self.focused = True
        elif e.type == pg.KEYDOWN:
            key = pg.key.name(e.key)
            if key not in self.pressed:
                self.pressed.add(key)
                self.action(key, e.pos if hasattr(e, "pos") else pg.mouse.get_pos())
        elif e.type == pg.KEYUP:
            key = pg.key.name(e.key)
            self.pressed.discard(key)
            if key == "p":
                game.cut_at = None
        elif e.type == pg.MOUSEWHEEL:
            # Some trackpads emit sub-unit deltas with integer x/y fields of zero.
            dx = getattr(e, "precise_x", None) or getattr(e, "x", 0)
            dy = getattr(e, "precise_y", None) or getattr(e, "y", 0)
            if abs(dx) > abs(dy):
                self.cam.yaw -= 0.06 * np.clip(dx, -4, 4)
            else:
                self.cam.distance *= np.exp(-0.085 * np.clip(dy, -4, 4))
        elif e.type == pg.MOUSEMOTION and self.orbit_button is not None:
            gain = 840 / self.hud.size[1]
            self.cam.yaw -= 0.006 * e.rel[0] * gain
            self.cam.pitch += 0.005 * e.rel[1] * gain
        elif e.type == pg.MOUSEBUTTONDOWN:
            self.focused = True
            if self.orbit_button is not None or game.drag or self.slicing:
                return True
            if e.button == pg.BUTTON_RIGHT:
                self.orbit_button = e.button
            if e.button == pg.BUTTON_LEFT:
                hot = self.hud.hit(e.pos)
                if hot:
                    self.action(hot, e.pos, button=True)
                elif pg.key.get_mods() & pg.KMOD_SHIFT or self.pressed.intersection(
                    ("left shift", "right shift")
                ):
                    self.orbit_button = e.button
                elif self.cutting or "p" in self.pressed:
                    self.idle = False
                    self.slicing = True
                    game.cut(self.cam.ray(e.pos))
                else:
                    self.origin = np.array(e.pos)
                    if not self.paused and game.grab(self.cam.ray(e.pos), self.cam.view[2, :3].copy()):
                        self.idle = False
                    else:
                        self.orbit_button = e.button
        elif e.type == pg.MOUSEBUTTONUP:
            if e.button == self.orbit_button:
                self.orbit_button = None
            if e.button == 1:
                self.slicing = False
                game.cut_at = None
                if game.drag:
                    click = np.linalg.norm(self.origin - e.pos) < 5
                    k, i = game.drag["kind"], game.drag["index"]
                    shelf = game.drag.get("shelf")
                    game.release()
                    if click and k == "can" and "o" not in self.pressed:
                        game.can.latched = not game.can.latched
                    if click and k == "duck" and shelf:
                        game.drop(np.array([(i - 1) * 0.14, 0.0]), i)
        return True

    def frame(self, pos, dt, fps):
        game, cam = self.game, self.cam
        keys = self.pressed | self.camera_taps
        self.camera_taps.clear()
        cam.yaw += dt * (("d" in keys or "right" in keys) - ("a" in keys or "left" in keys)) * 1.4
        cam.pitch += dt * (("up" in keys) - ("down" in keys)) * 1.1
        cam.distance *= np.exp(dt * (("s" in keys) - ("w" in keys)))
        cam.update(self.hud.size)
        ray = cam.ray(pos)
        if game.drag:
            game.move(ray)
        if (self.slicing or "p" in keys) and not self.orbit_button and not self.hud.hit(pos):
            game.cut(ray)
        height = ("e" in keys) - ("q" in keys)
        if height:
            self.idle = False
        if not (self.paused or self.idle):
            start = time.perf_counter()
            game.tick("o" in keys, height)
            self.sim_ms = 0.88 * self.sim_ms + 0.12 * 1000 * (time.perf_counter() - start)
        if game.drag:
            hovered = game.drag["kind"], game.drag["index"]
        else:
            hovered = ("", None) if self.hud.hit(pos) else game.pick(ray)
        hand = bool(self.hud.hit(pos) or hovered[0])
        if self.hand != hand:
            self.hand = hand
            pg.mouse.set_cursor(pg.SYSTEM_CURSOR_HAND if hand else pg.SYSTEM_CURSOR_ARROW)
        self.render.draw(game, cam, hovered)
        self.hud.draw(game, cam, pos, hovered, self.paused, fps, self.sim_ms, self.render.raw, self.cutting)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--res", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    ap.add_argument("--english", action="store_true")
    ap.add_argument(
        "--original-scale", action="store_true", help="Use 11 cm ducks, as in the film, instead of 15.5 cm."
    )
    args = ap.parse_args()
    ti_setup.init("gpu")
    print("Preparing the hammock and warming up the solver...", flush=True)
    game = Garden(duck_size=0.11 if args.original_scale else 0.155)
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
    pg.display.init()
    try:
        desktop = pg.display.get_desktop_sizes()[0]
        factor = min(1.0, (desktop[0] - 60) / 1440, (desktop[1] - 120) / 840)
        size = tuple(args.res or [round(v * factor) for v in (1440, 840)])
        pg.display.gl_set_attribute(pg.GL_CONTEXT_MAJOR_VERSION, 4 if sys.platform == "darwin" else 3)
        pg.display.gl_set_attribute(pg.GL_CONTEXT_MINOR_VERSION, 1 if sys.platform == "darwin" else 3)
        pg.display.gl_set_attribute(pg.GL_CONTEXT_PROFILE_MASK, pg.GL_CONTEXT_PROFILE_CORE)
        pg.display.set_caption("Water Garden  |  ACG 2026")
        pg.display.set_mode(size, pg.OPENGL | pg.DOUBLEBUF, vsync=0)
        ctx = gl.create_context(require=330)
        play = Play(ctx, size, game, args.english)
        clock = pg.time.Clock()
        print("Ready. Click the can or hold O to pour. R resets. Esc exits.", flush=True)
        first_frame = True
        while True:
            dt = min(0.06, clock.tick(30 if play.idle or play.paused else 60) / 1000.0)
            for e in pg.event.get():
                if not play.event(e):
                    return
            if not play.focused and not first_frame:
                pg.time.wait(60)
                continue
            play.frame(pg.mouse.get_pos(), dt, clock.get_fps())
            pg.display.flip()
            if first_frame:
                print("Window visible", size, ctx.info["GL_RENDERER"], flush=True)
                first_frame = False
    finally:
        pg.quit()


if __name__ == "__main__":
    main()
