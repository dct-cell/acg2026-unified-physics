"""A small real-time OpenGL renderer. Only the live view uses these shaders."""

from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image

from scenes import backyard as yard
from viewer.garden import look_at, unit
from viewer.garden_art import ROOT, Scenery, textured_model

SHADERS = Path(__file__).parent / "shaders"
SUN = unit(np.array([-1.8, -0.95, 2.45]))


def mat(uniform, a):
    uniform.write(np.ascontiguousarray(a.T, "f4"))


def texture(ctx, image):
    tex = ctx.texture(image.size, 3, image.convert("RGB").tobytes())
    tex.build_mipmaps()
    tex.anisotropy = 4.0
    return tex


class Mesh:
    def __init__(self, render, verts, idx=None, kind=0, tex=None):
        self.kind, self.texture = kind, tex or render.wood
        self.vb = render.ctx.buffer(np.ascontiguousarray(verts, "f4"))
        self.ib = render.ctx.buffer(np.ascontiguousarray(idx, "i4")) if idx is not None else None
        self.solid = render.ctx.vertex_array(
            render.solid, [(self.vb, "3f 3f 3f 2f", "position", "normal", "tint", "uv")], self.ib
        )
        self.depth = render.ctx.vertex_array(render.depth, [(self.vb, "3f 32x", "position")], self.ib)
        self.count = int(idx.size) if idx is not None else len(verts)

    def draw(self, prog, model, highlight, depth):
        if not self.count:
            return
        mat(prog["model"], model)
        if depth:
            self.depth.render(vertices=self.count)
        else:
            prog["kind"].value = self.kind
            prog["hover"].value = float(highlight)
            self.texture.use(0)
            self.solid.render(vertices=self.count)


class GardenRenderer:
    def __init__(self, ctx, game, size):
        self.ctx = ctx
        self.solid = ctx.program(
            vertex_shader=(SHADERS / "garden.vert").read_text(),
            fragment_shader=(SHADERS / "garden.frag").read_text(),
        )
        self.depth = ctx.program(
            vertex_shader="""#version 330
            uniform mat4 lightVP, model;
            in vec3 position;
            void main(){gl_Position=lightVP*model*vec4(position,1.);}
        """,
            fragment_shader="""#version 330
            void main() {}
        """,
        )
        self.solid["diffuse"].value = 0
        self.solid["shadow"].value = 1
        self.solid["light"].value = tuple(SUN)
        centre = np.array([0.0, 0.0, 0.43])
        ortho = np.diag([1 / 2.65, 1 / 2.65, -1 / 6.0, 1.0])
        ortho[2, 3] = -1.0
        light_vp = ortho @ look_at(centre + SUN * 6.0, centre)
        for prog in (self.depth, self.solid):
            mat(prog["lightVP"], light_vp)
        self.map = ctx.depth_texture((2048, 2048))
        self.map.compare_func = "<="
        self.map.repeat_x = self.map.repeat_y = False
        self.shadow = ctx.framebuffer(depth_attachment=self.map)
        self.wood = texture(ctx, Image.open(ROOT / "assets/textures/wood_floor_deck/diffuse.jpg"))
        linen = texture(ctx, Image.open(ROOT / "assets/textures/rough_linen/diffuse.jpg"))
        self.set = Mesh(self, Scenery().garden())
        plane = np.array([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0]], dtype="f4")
        self.floor = Mesh(
            self,
            np.column_stack((plane, np.tile([0, 0, 1, 1, 1, 1, 0, 0], (4, 1)))),
            np.array([0, 1, 2, 0, 2, 3]),
            1,
        )
        # The corner ties disappear with their pins.
        self.ties = []
        for x, y in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            obj = Scenery()
            obj.rod([x * 0.59, y * 0.59, 0.855], [x * 0.506, y * 0.506, 0.85], 0.008, "ffe8bc", 8)
            obj.ball([x * 0.51, y * 0.51, 0.85], 0.018, "e7b472")
            self.ties.append(Mesh(self, obj.data()))
        v, i, img = textured_model(yard.CAN)
        v[:, 6:9] = 0
        v[v[:, 1] < -0.237, 6] = 1
        v[(v[:, 2] < 0.011) & (v[:, 1] > -0.08), 7] = 1
        self.can = Mesh(self, v, i, 4, texture(ctx, img))
        duck = game.world.scene.rigids[0]
        v, i, img = textured_model(yard.DUCK, np.asarray(duck.render_model["matrix"]))
        self.duck = Mesh(self, v, i, 3, texture(ctx, img))
        cloth = game.world.scene.cloths[0]
        self.cv = np.zeros((game.ncloth, 11), "f4")
        self.cv[:, 9:11] = cloth.vertices[:, :2] / 1.2 + 0.5
        self.cloth = Mesh(self, self.cv, game.faces, 2, linen)
        self.last_faces = game.faces
        self.particles = ctx.program(
            vertex_shader=(SHADERS / "water.vert").read_text(),
            fragment_shader=(SHADERS / "water.frag").read_text(),
        )
        self.water = ctx.buffer(reserve=game.world.capacity * 12, dynamic=True)
        self.quad = ctx.vertex_array(self.particles, [(self.water, "3f/i", "particle")])
        vert = (SHADERS / "full.vert").read_text()
        self.blur = ctx.program(vertex_shader=vert, fragment_shader=(SHADERS / "blur.frag").read_text())
        self.blur_vao = ctx.vertex_array(self.blur, [])
        self.resolve = ctx.program(vertex_shader=vert, fragment_shader=(SHADERS / "resolve.frag").read_text())
        self.resolve_vao = ctx.vertex_array(self.resolve, [])
        self.resolve["base"].value = 0
        self.resolve["solidZ"].value = 1
        self.resolve["surface"].value = 2
        self.raw = False
        self.resize(size)

    def resize(self, size):
        self.size = size
        ctx = self.ctx
        self.base = ctx.texture(size, 4)
        self.z = ctx.depth_texture(size)
        self.z.compare_func = ""
        self.z.filter = (gl.NEAREST, gl.NEAREST)
        self.image = ctx.framebuffer([self.base], self.z)
        self.fluid = ctx.texture(size, 1, dtype="f4")
        self.smoothed = ctx.texture(size, 1, dtype="f4")
        for obj in (self.fluid, self.smoothed, self.base, self.z):
            obj.repeat_x = obj.repeat_y = False
        self.pass1 = ctx.framebuffer([self.fluid], ctx.depth_renderbuffer(size))
        self.pass2 = ctx.framebuffer([self.smoothed])
        self.resolve["pixel"].value = (1.0 / size[0], 1.0 / size[1])

    def draw(self, game, cam, hover=("", None)):
        ctx = self.ctx
        cv = self.cv
        cv[:, :3] = game.x[: game.ncloth]
        cv[:, 6] = game.wetness
        grid = cv[:, :3].reshape(int(np.sqrt(len(cv))), -1, 3)
        u, v = np.gradient(grid, axis=(0, 1))
        normals = np.cross(u, v).reshape(-1, 3)
        cv[:, 3:6] = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-9)
        self.cloth.vb.write(cv)
        if game.mesh_faces is not self.last_faces:
            self.last_faces = game.mesh_faces
            self.cloth.count = game.mesh_faces.size
            if self.cloth.count:
                self.cloth.ib.write(game.mesh_faces)
        identity = np.eye(4)
        items = [
            (self.floor, identity, 0.0),
            (self.set, identity, 0.0),
            (self.cloth, identity, 0.0),
            (self.can, game.can.matrix(), hover[0] == "can"),
        ]
        for tie, linked in zip(self.ties, game.corner):
            if linked:
                items.append((tie, identity, 0.0))
        for j, (p, r) in enumerate(zip(game.centres, game.rotations)):
            m = np.eye(4)
            m[:3, 3], m[:3, :3] = p, r
            items.append((self.duck, m, hover == ("duck", j)))
        ctx.enable_only(gl.DEPTH_TEST)
        self.shadow.use()
        self.shadow.clear(depth=1.0)
        for mesh, model, high in items[1:]:
            mesh.draw(self.depth, model, high, True)
        self.image.use()
        self.image.clear(0.74, 0.89, 0.87, 1.0)
        self.map.use(1)
        self.solid["eye"].value = tuple(cam.eye)
        mat(self.solid["vp"], cam.vp)
        for mesh, model, high in items:
            mesh.draw(self.solid, model, high, False)
        self.pass1.use()
        self.pass1.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        if len(game.water):
            self.water.write(np.ascontiguousarray(game.water, dtype="f4"))
            mat(self.particles["view"], cam.view)
            mat(self.particles["projection"], cam.proj)
            self.particles["radius"].value = game.world.radius * (1.03 if self.raw else 1.62)
            self.quad.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=len(game.water))
        ctx.disable(gl.DEPTH_TEST)
        if len(game.water) and not self.raw:
            for target, tex, direction in (
                (self.pass2, self.fluid, (1.0 / self.size[0], 0.0)),
                (self.pass1, self.smoothed, (0.0, 1.0 / self.size[1])),
            ):
                target.use()
                tex.use(0)
                self.blur["axis"].value = direction
                self.blur_vao.render(vertices=3)
        ctx.screen.use()
        ctx.viewport = (0, 0, *self.size)
        self.base.use(0)
        self.z.use(1)
        self.fluid.use(2)
        self.resolve["light"].value = tuple(cam.view[:3, :3] @ SUN)
        self.resolve["scale"].value = (1 / cam.proj[0, 0], 1 / cam.proj[1, 1])
        self.resolve["projA"].value = cam.proj[2, 2]
        self.resolve["projB"].value = cam.proj[2, 3]
        self.resolve["raw"].value = self.raw
        self.resolve_vao.render(vertices=3)
