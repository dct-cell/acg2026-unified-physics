"""Storyboard of a scene's shots from the simulation data: no rendering, seconds per shot.

Every shot's camera (render/camera_track.py) looks at a few of its frames; water, cloth and bodies
are drawn as points together with the props (in grey, at their pose of the moment), the deck grid,
the tub, posts and strings, so framing and composition can be checked before anything is rendered.
The frame is the render's (16:9 by default), with thirds lines.

    python render/storyboard.py out/balloon --out renders/storyboard_balloon.png
    python render/storyboard.py out/balloon --shots fall --per-shot 6 --look my_shots.json
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from render.blender.acgblend.layout import post_positions  # noqa: E402
from render.blender.acgblend.settings import resolve  # noqa: E402
from acgsim.config import parse_frames  # noqa: E402
from acgsim.export import frame_files, load_frame, load_meta  # noqa: E402
from acgsim.geometry.shapes import load_asset  # noqa: E402
from acgsim.scene import TUB  # noqa: E402
from render.camera_track import shot_path  # noqa: E402

SENSOR = 36.0  # mm, horizontal (the renderer's camera)


class Projector:
    """Pinhole projection of the renderer's camera: points -> frame coordinates, in frame widths
    from the centre (x right, y up), and the depth along the view."""

    def __init__(self, location, target, lens):
        self.loc = np.asarray(location, float)
        self.fwd = np.asarray(target, float) - self.loc
        self.fwd /= np.linalg.norm(self.fwd)
        self.right = np.cross(self.fwd, (0.0, 0.0, 1.0))
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.fwd)
        self.scale = lens / SENSOR

    def __call__(self, p):
        d = np.asarray(p, float).reshape(-1, 3) - self.loc
        z = d @ self.fwd
        z = np.where(z > 1e-3, z, np.nan)  # behind the camera: not drawn
        return np.stack([(d @ self.right) / z, (d @ self.up) / z], 1) * self.scale, z


def scenery(meta, cfg):
    """Polylines of the static scene: deck grid, tub rim and floor, posts, strings."""
    lines = []
    for c in np.arange(-2.0, 2.01, 0.25):
        s = np.linspace(-2.0, 2.0, 81)
        lines += [np.stack([s, np.full_like(s, c), 0 * s], 1), np.stack([np.full_like(s, c), s, 0 * s], 1)]
    for col in meta["colliders"]:
        if col["kind"] == TUB:
            a, (r0, r1, h) = np.asarray(col["a"]), col["b"]
            phi = np.linspace(0, 2 * np.pi, 73)
            ring = np.stack([np.cos(phi), np.sin(phi), 0 * phi], 1)
            lines += [a + ring * r0, a + ring * r1 + (0, 0, h)]
            lines += [np.stack([a + ring[k] * r0, a + ring[k] * r1 + (0, 0, h)]) for k in range(0, 72, 9)]
    for x, y, h in post_positions(cfg):
        lines.append(np.array([[x, y, 0.0], [x, y, h]]))
    for s in cfg.get("strings") or []:
        lines.append(np.array([s["bottom"], s["top"]]))
    return lines


class PropPoints:
    """Vertices of the scene's props (a sample of them), placed at a time: the prop's matrix, or its
    key nearest in time."""

    def __init__(self, cfg, n=4000):
        self.props = []
        for prop in cfg.get("props") or []:
            v, _ = load_asset(ROOT / prop["path"])
            v = v[np.random.default_rng(0).permutation(len(v))[:n]]
            keys = prop.get("keys") or [{"time": 0.0, "matrix": prop["matrix"]}]
            self.props.append((v, np.array([k["time"] for k in keys]), np.array([k["matrix"] for k in keys])))

    def at(self, t):
        for v, times, mats in self.props:
            M = mats[int(np.argmin(np.abs(times - t)))] if t >= times[0] else np.asarray(mats[0])
            yield v @ M[:3, :3].T + M[:3, 3]


def bodies(meta, fr):
    """Points of everything that moves: (points, colour) per kind."""
    out = []
    x = fr.get("fluid_x")
    if x is not None and len(x):
        step = max(1, len(x) // 60000)
        out.append((x[::step], "#2b7bd6"))
    k = 0
    while f"cloth{k}_x" in fr:
        out.append((fr[f"cloth{k}_x"], "#e08a2c"))
        k += 1
    for b, body in enumerate(meta["rigids"]):
        pts = np.asarray(body.get("points", body["vertices"]), float)  # older exports: the render mesh
        out.append((fr["rigid_com"][b] + pts @ fr["rigid_R"][b].T, "#c0392b"))
    return out


def draw(ax, meta, cfg, fr, pose, aspect, props):
    proj = Projector(*pose)
    h = 0.5 / aspect
    for line in scenery(meta, cfg):
        uv, _ = proj(line)
        ax.plot(uv[:, 0], uv[:, 1], color="0.75", lw=0.5)
    for pts in props.at(float(fr["time"])):
        uv, _ = proj(pts)
        ax.scatter(uv[:, 0], uv[:, 1], s=0.3, c="0.45", linewidths=0, alpha=0.6)
    for pts, colour in bodies(meta, fr):
        uv, z = proj(pts)
        ax.scatter(uv[:, 0], uv[:, 1], s=0.3, c=colour, linewidths=0, alpha=0.6)
    for k in (-1, 1):  # thirds
        ax.axvline(k / 6, color="0.85", lw=0.5)
        ax.axhline(k * h / 3, color="0.85", lw=0.5)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-h, h)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sim_dir")
    ap.add_argument("--shots", nargs="*", default=None, help="names (default: all)")
    ap.add_argument("--look", nargs="*", default=[], help="look files, as for the renderer (they may set shots)")
    ap.add_argument("--set", nargs="*", default=[], help="single render settings, as for the renderer")
    ap.add_argument("--per-shot", type=int, default=4, help="frames shown per shot")
    ap.add_argument("--res", type=int, nargs=2, default=(1920, 1080), help="the render's resolution (aspect)")
    ap.add_argument("--out", required=True, help="PNG")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = Path(args.sim_dir)
    meta, files = load_meta(sim), frame_files(sim)
    cfg = resolve(meta.get("render", {}), args.look, args.set)
    shots = [s for s in cfg["shots"] if not args.shots or s["name"] in args.shots]
    if not shots:
        raise SystemExit(f"no shots to draw (the scene has {[s['name'] for s in cfg['shots']]})")
    aspect = args.res[0] / args.res[1]
    props = PropPoints(cfg)
    fig, axes = plt.subplots(len(shots), args.per_shot, squeeze=False,
                             figsize=(3.2 * args.per_shot, 3.2 / aspect * len(shots) + 0.35 * len(shots)))
    for row, shot in zip(axes, shots):
        frames = [f for f in parse_frames(shot["frames"]) if f in files]
        if not frames:
            row[0].set_title(f"{shot['name']}: no exported frames", fontsize=7)
            continue
        path = shot_path(shot, frames, meta, lambda f: load_frame(files[f]))
        picks = np.unique(np.linspace(0, len(frames) - 1, args.per_shot).round().astype(int))
        for ax, k in zip(row, picks):
            f = frames[k]
            pose = (path["location"][k], path["target"][k], path["lens"][k])
            draw(ax, meta, cfg, load_frame(files[f]), pose, aspect, props)
            ax.set_title(f"{shot['name']}  f{f} ({f / meta['fps']:.3f} s)  {path['lens'][k]:.0f} mm", fontsize=7)
        for ax in row[len(picks):]:
            ax.axis("off")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"storyboard: {args.out} ({len(shots)} shots)")


if __name__ == "__main__":
    main()
