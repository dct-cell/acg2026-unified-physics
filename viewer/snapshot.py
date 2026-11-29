"""Off-screen GGUI snapshots for quick visual checks (no window needed)."""

import taichi as ti

from viewer.view import WorldView


class Snapshotter:
    def __init__(self, world, camera=None, res=(1280, 720)):
        self.window = ti.ui.Window("acgsim", res, show_window=False, vsync=False)
        self.canvas = self.window.get_canvas()
        self.canvas.set_background_color((0.08, 0.08, 0.1))
        self.scene = self.window.get_scene()
        self.camera = ti.ui.Camera()
        cam = camera or {"pos": (1.4, -1.6, 1.0), "look": (0.0, 0.0, 0.25)}
        self.camera.position(*cam["pos"])
        self.camera.lookat(*cam["look"])
        self.camera.up(0.0, 0.0, 1.0)
        self.camera.fov(40)
        self.view = WorldView(world)

    def save(self, path):
        self.scene.set_camera(self.camera)
        self.view.draw(self.scene)
        self.canvas.scene(self.scene)
        self.window.save_image(str(path))
