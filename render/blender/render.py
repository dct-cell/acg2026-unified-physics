"""Headless Blender (4.2 LTS, Cycles) renderer for acgsim exports.

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 -P render/blender/render.py -- \
        --sim out/backyard --frames 0:600:2 --samples 128 --res 1920 1080 --out renders/backyard

Reads  <sim>/scene.json              static data + the scene's "render" settings (acgblend/settings.py)
       <sim>/frames/NNNNN.npz        cloth / rigid state per frame
       <sim>/<mesh-dir>/fluid_NNNNN.ply   water surface (render/reconstruct.py)
Writes <out>/NNNNN.png, and <out>/look.json with the settings the frames were made with: a directory
never mixes frames of different settings (--force overrides).

The scene is built by the acgblend package next to this script; --dump-scene writes a JSON summary
of it instead of rendering (for checking what a change to the renderer does).
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bpy  # noqa: E402

from acgblend.camera import CameraPath, CameraRig  # noqa: E402
from acgblend.dump import dump_scene  # noqa: E402
from acgblend.dynamic import ClothView, ParticleView, RigidViews, Rigging, WaterView, WhitewaterView  # noqa: E402
from acgblend.lighting import setup_bloom, setup_caustics, setup_color, setup_cycles, setup_world  # noqa: E402
from acgblend.materials import adjust_materials  # noqa: E402
from acgblend.set_dressing import Props, add_floor, add_glass_tank, add_posts, add_strings  # noqa: E402
from acgblend.settings import cloth_settings, find_shot, frame_settings, parse_args, resolve  # noqa: E402
from acgblend.wet import WetView  # noqa: E402
from acgsim.config import Stamp, digest, parse_frames  # noqa: E402
from acgsim.export import frame_files, load_frame, load_meta  # noqa: E402

import numpy as np  # noqa: E402


def cloth_rest_positions(meta, files):
    """Initial cloth vertices (UV layout): from scene.json, or the first exported frame of older exports."""
    if all("vertices" in cm for cm in meta["cloths"]):
        return [np.asarray(cm["vertices"], np.float32) for cm in meta["cloths"]]
    first = load_frame(files[min(files)])
    return [first[f"cloth{ci}_x"] for ci in range(len(meta["cloths"]))]


def video_step(timeline, frame):
    """Simulation frames between this video frame and the next one (the previous one at the end)."""
    k = timeline.index(frame) if frame in timeline else -1
    if 0 <= k < len(timeline) - 1:
        return abs(timeline[k + 1] - frame)
    return abs(frame - timeline[k - 1]) if k > 0 else 1


def neighbours(files, frame):
    """This frame and the exported frames right before and after it (for keyframed motion)."""
    before = [f for f in files if f < frame]
    after = [f for f in files if f > frame]
    return ([max(before)] if before else []) + [frame] + ([min(after)] if after else [])


def main():
    args = parse_args()
    sim = Path(args.sim)
    meta = load_meta(sim)
    cfg = resolve(meta.get("render", {}), args.look, args.assignments, shot=args.shot)
    out_dir = Path(args.out or ROOT / "renders" / meta["name"])
    args.mesh_dir = args.mesh_dir or cfg["surface"]["dir"]
    files = frame_files(sim)
    wanted = [f for f in parse_frames(args.frames) if f in files]
    path = None
    if args.shot:  # the shot's frames are the timeline, its camera path comes from render/camera_track.py
        shot = find_shot(cfg, args.shot)
        in_shot = set(parse_frames(shot["frames"]))
        wanted = [f for f in wanted if f in in_shot]
        args.timeline = args.timeline or shot["frames"]
        path_file = sim / "camera" / f"{args.shot}.json"
        path = json.loads(path_file.read_text()) if path_file.exists() else {}
        if path.get("shot") != digest(shot):
            raise SystemExit(f"{path_file} is missing or was made for another version of the shot: "
                             f"python render/camera_track.py {sim} --shots {args.shot} (with the same --look/--set)")
    if not args.dump_scene:
        stamp = Stamp(out_dir, {"sim": str(sim.resolve()), "mesh_dir": args.mesh_dir, "res": list(args.res),
                                "samples": args.samples, "settings": frame_settings(cfg, args.shot)},
                      name="look.json")
        stamp.check(has_files=any(out_dir.glob("*.png")), force=args.force)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles(args, cfg)
    setup_color(cfg)
    setup_bloom(cfg)
    setup_world(cfg)
    camera = CameraPath(cfg, path) if path else CameraRig(cfg)
    add_floor(cfg)
    add_posts(cfg)
    add_strings(cfg)
    if cfg["glass_tank"]:
        add_glass_tank(meta)
    props = Props(cfg)
    rigging = Rigging(cfg, meta) if cfg["rigging"] and meta["cloths"] and "pinned" in meta["cloths"][0] else None
    particles = ParticleView(meta) if cfg["view"] == "particles" else None
    if not particles:
        water = WaterView(cfg, sim / args.mesh_dir)
        cloths = [ClothView(ci, np.asarray(cm["triangles"], np.int32), x0, cloth_settings(cfg, ci),
                            cm.get("pre_tension", 1.0))
                  for ci, (cm, x0) in enumerate(zip(meta["cloths"], cloth_rest_positions(meta, files)))]
        bodies = RigidViews(meta)
        whitewater = WhitewaterView(cfg, sim, sim / args.mesh_dir, meta["radius"])
    adjust_materials(cfg["material_overrides"])
    if not particles:  # after the overrides: the wet look keeps a material's own clear coat
        wet = WetView(cfg, sim, bodies.bodies)
        if cfg["water"]["shadows"] == "caustics":
            setup_caustics(water.obj)

    blur = cfg["motion_blur"]["enabled"]
    timeline = parse_frames(args.timeline) if args.timeline else None  # None: every frame is one step
    if blur:
        sc = bpy.context.scene
        sc.render.use_motion_blur = True
        sc.render.motion_blur_position = "CENTER"
        sc.render.fps, sc.render.fps_base = int(round(meta["fps"])), 1.0  # one scene frame = one sim frame

    for fi in wanted:
        target = out_dir / f"{fi:05d}.png"
        if args.skip_existing and not args.force and target.exists():
            continue
        t0 = time.perf_counter()
        fr = load_frame(files[fi])
        if particles:
            particles.update(fr)
        else:
            water.update(fi)
            whitewater.update(fi)
            for cv in cloths:
                cv.update(fr)
            bodies.update(fr)
            wet.update(fi, float(fr["time"]))
        props.pose(float(fr["time"]))
        if rigging:
            rigging.update(fr)
        camera.pose(fi)
        if blur:
            step = video_step(timeline, fi) if timeline else 1
            bpy.context.scene.render.motion_blur_shutter = cfg["motion_blur"]["shutter"] * step
            near = [(f, fr if f == fi else load_frame(files[f])) for f in neighbours(files, fi)]
            if not particles:
                bodies.keyframe(near)
            props.keyframe([(f, float(data["time"])) for f, data in near])
            if rigging:
                rigging.keyframe(near)
            camera.keyframe([f for f, _ in near])
            bpy.context.scene.frame_set(fi)
        bpy.context.scene.cycles.seed = fi if cfg["cycles"]["animated_seed"] else 0
        if args.dump_scene:
            dump_scene(args.dump_scene)
            return
        partial = target.with_name(f"partial_{target.name}")  # renamed when whole: a killed job leaves no
        bpy.context.scene.render.filepath = str(partial)       # half-written frame for --skip-existing
        bpy.ops.render.render(write_still=True)
        partial.replace(target)
        print(f"[render] frame {fi} done in {time.perf_counter() - t0:.1f}s", flush=True)
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "scene.blend"))


main()
