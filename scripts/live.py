"""Real-time interactive viewer: run a scene live and play with it (GGUI window).

    python scripts/live.py scenes/backyard.py --set radius=0.008
    python scripts/live.py scenes/balloon.py --set radius=0.003

  left drag    grab what is under the cursor and pull it (cloth, a rigid body, a handful of water)
  right drag   orbit           W / S  zoom           A / D  turn           up / down  raise / lower view
  P            puncture the cloth under the cursor (pops the balloon, cuts the hammock)
  F            throw a rigid body from the camera along the cursor ray
  O            start / stop pouring            U  release all cloth pins
  SPACE        pause            R  reset        ESC  quit
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class OrbitCamera:
    """Turntable camera around a target point, z up (GGUI's own camera control assumes y up)."""

    def __init__(self, pos, look, fov=40.0):
        self.target = np.asarray(look, float)
        d = np.asarray(pos, float) - self.target
        self.distance = float(np.linalg.norm(d))
        self.azimuth = math.atan2(d[1], d[0])
        self.elevation = math.asin(d[2] / self.distance)
        self.fov = fov
        self.last_cursor = None

    @property
    def position(self):
        ce = math.cos(self.elevation)
        return self.target + self.distance * np.array([ce * math.cos(self.azimuth), ce * math.sin(self.azimuth),
                                                       math.sin(self.elevation)])

    def update(self, window, dt, ti):
        cursor = np.asarray(window.get_cursor_pos())
        if window.is_pressed(ti.ui.RMB) and self.last_cursor is not None:
            dx, dy = cursor - self.last_cursor
            self.azimuth -= 4.0 * dx
            self.elevation = float(np.clip(self.elevation - 3.0 * dy, -1.2, 1.5))
        self.last_cursor = cursor
        zoom = (window.is_pressed("s") - window.is_pressed("w")) * dt
        self.distance *= math.exp(1.5 * zoom)
        self.azimuth += 1.5 * dt * (window.is_pressed("a") - window.is_pressed("d"))
        self.target[2] += 0.5 * dt * self.distance * (window.is_pressed(ti.ui.UP) - window.is_pressed(ti.ui.DOWN))

    def apply(self, camera):
        camera.position(*self.position)
        camera.lookat(*self.target)
        camera.up(0.0, 0.0, 1.0)
        camera.fov(self.fov)

    def ray(self, cursor, aspect):
        """World-space ray through a cursor position in [0, 1]^2 (origin bottom left)."""
        o = self.position
        f = (self.target - o) / np.linalg.norm(self.target - o)
        r = np.cross(f, [0.0, 0.0, 1.0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        s = math.tan(math.radians(self.fov) / 2)
        d = f + (2 * cursor[0] - 1) * s * aspect * r + (2 * cursor[1] - 1) * s * u
        return o, d / np.linalg.norm(d)


class LiveSession:
    """The interactive operations, independent of the window's event handling."""

    THROW_SPEED = 5.0

    def __init__(self, world):
        from acgsim.scene import CLOTH, FLUID

        self.CLOTH, self.FLUID = CLOTH, FLUID
        self.world = world
        self.initial = world.save_state()
        self.grabbed = None  # (indices, offsets from the grabbed particle, depth along the ray)
        self.next_body = 0
        self.message = ""

    def grab(self, ray):
        w = self.world
        o, d = ray
        i = w.pick(o, d, 3.0 * w.radius)
        if i < 0:
            return
        x = w.x.to_numpy()[: w.n]
        if w.phase.to_numpy()[i] == self.FLUID:  # a handful of water
            near = np.nonzero((np.linalg.norm(x - x[i], axis=1) < 10.0 * w.radius)
                              & (w.phase.to_numpy()[: w.n] == self.FLUID))[0]
        else:
            near = np.array([i])
        self.grabbed = (near, x[near] - x[i], float((x[i] - o) @ d))
        self.drag(ray)

    def drag(self, ray):
        if self.grabbed is not None:
            idx, offsets, depth = self.grabbed
            o, d = ray
            self.world.attach(idx, o + depth * d + offsets)

    def release(self):
        self.grabbed = None
        self.world.detach()

    def puncture(self, ray):
        w = self.world
        if w.cloth is None:
            return
        i = w.pick(*ray, 4.0 * w.radius, phase=self.CLOTH)
        if i >= 0:
            w.cloth.puncture(w.x.to_numpy()[i], 4.0 * w.radius)
            self.message = "puncture"

    def throw(self, ray):
        w = self.world
        if w.rigid is None:
            return
        o, d = ray
        k = self.next_body % w.rigid.n_bodies
        self.next_body += 1
        w.throw_body(k, o + 0.3 * d, d * self.THROW_SPEED)
        self.message = f"throw {w.scene.rigids[k].name}"

    def unpin(self):
        for ci, cloth in enumerate(self.world.scene.cloths):
            self.world.release_pins(ci, np.arange(len(cloth.pinned)))
        self.message = "pins released"

    def pour(self):
        self.world.toggle_emitters()
        self.message = "pour on/off"

    def reset(self):
        self.release()
        self.world.load_state(self.initial)
        self.message = "reset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--set", nargs="*", default=[], help="scene build kwargs, e.g. radius=0.008")
    ap.add_argument("--res", type=int, nargs=2, default=(1600, 900))
    args = ap.parse_args()

    from acgsim import ti_setup

    ti_setup.init("gpu")
    import taichi as ti

    from acgsim.world import World
    from scripts.sim import load_scene_module
    from viewer.view import WorldView

    kwargs = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    scene = load_scene_module(args.scene).build(**kwargs)
    world = World(scene)
    session = LiveSession(world)
    print(__doc__)

    window = ti.ui.Window(f"acgsim live - {scene.name}", tuple(args.res), vsync=True)
    canvas = window.get_canvas()
    canvas.set_background_color((0.08, 0.08, 0.1))
    scene3d = window.get_scene()
    camera = ti.ui.Camera()
    cam = scene.render.get("preview_camera", {"pos": (1.4, -1.6, 1.0), "look": (0.0, 0.0, 0.25)})
    orbit = OrbitCamera(cam["pos"], cam["look"])
    view = WorldView(world)
    gui = window.get_gui()
    aspect = args.res[0] / args.res[1]
    paused, last, sim_ms = False, time.perf_counter(), 0.0

    while window.running:
        ray = orbit.ray(window.get_cursor_pos(), aspect)
        for e in window.get_events(ti.ui.PRESS):
            key = e.key
            if key == ti.ui.ESCAPE:
                window.running = False
            elif key == ti.ui.LMB:
                session.grab(ray)
            elif key == ti.ui.SPACE:
                paused = not paused
            elif key in ("r", "p", "f", "o", "u"):
                {"r": session.reset, "p": lambda: session.puncture(ray), "f": lambda: session.throw(ray),
                 "o": session.pour, "u": session.unpin}[key]()
        for e in window.get_events(ti.ui.RELEASE):
            if e.key == ti.ui.LMB:
                session.release()
        now = time.perf_counter()
        orbit.update(window, now - last, ti)
        last = now
        session.drag(ray)
        if not paused:
            t0 = time.perf_counter()
            world.step_frame()
            ti.sync()
            sim_ms = 0.9 * sim_ms + 0.1 * (time.perf_counter() - t0) * 1e3

        orbit.apply(camera)
        scene3d.set_camera(camera)
        view.draw(scene3d)
        canvas.scene(scene3d)
        with gui.sub_window("acgsim", 0.01, 0.01, 0.24, 0.2) as g:
            g.text(f"{scene.name}: {world.n} particles, t = {world.time:.2f} s")
            g.text(f"simulation {sim_ms:.0f} ms / frame" + ("  (paused)" if paused else ""))
            g.text("drag: grab  P: puncture  F: throw  O: pour  U: unpin  R: reset")
            if session.message:
                g.text(session.message)
        window.show()


if __name__ == "__main__":
    main()
