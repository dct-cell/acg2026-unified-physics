"""The camera: a static pose, or a smooth path through key poses."""

import bpy
import numpy as np
from mathutils import Vector

from .common import link


def smoothstep(a):
    a = min(max(a, 0.0), 1.0)
    return a * a * (3.0 - 2.0 * a)


class CameraRig:
    """Static camera, or a smooth path through key poses (location / target / lens per frame)."""

    def __init__(self, cfg):
        self.keys = cfg["camera_keys"]
        c = cfg["camera"]
        data = bpy.data.cameras.new("Camera")
        data.sensor_width = 36.0
        self.obj = link(bpy.data.objects.new("Camera", data))
        bpy.context.scene.camera = self.obj
        self.fstop = c.get("fstop", 0.0)
        if not self.keys:
            self.keys = [{"frame": 0, "location": c["location"], "target": c["target"], "lens": c["lens"]}]
        if self.fstop > 0:
            data.dof.use_dof = True
            data.dof.aperture_fstop = self.fstop

    def pose(self, frame):
        ks = self.keys
        if frame <= ks[0]["frame"] or len(ks) == 1:
            a, b, t = ks[0], ks[0], 0.0
        elif frame >= ks[-1]["frame"]:
            a, b, t = ks[-1], ks[-1], 0.0
        else:
            j = next(i for i in range(1, len(ks)) if ks[i]["frame"] >= frame)
            a, b = ks[j - 1], ks[j]
            t = smoothstep((frame - a["frame"]) / (b["frame"] - a["frame"]))
        loc = Vector(a["location"]).lerp(Vector(b["location"]), t)
        tgt = Vector(a["target"]).lerp(Vector(b["target"]), t)
        self.obj.location = loc
        self.obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        self.obj.data.lens = a["lens"] + (b["lens"] - a["lens"]) * t
        self.obj.data.dof.focus_distance = (tgt - loc).length

    def keyframe(self, frames):
        """Motion blur: the poses at these scene frames become linear keyframes."""
        self.obj.animation_data_clear()
        self.obj.data.animation_data_clear()
        for f in frames:
            self.pose(f)
            self.obj.keyframe_insert("location", frame=f)
            self.obj.keyframe_insert("rotation_euler", frame=f)
            self.obj.data.keyframe_insert("lens", frame=f)
            self.obj.data.dof.keyframe_insert("focus_distance", frame=f)
        for idb in (self.obj, self.obj.data):
            for fc in idb.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"


class CameraPath(CameraRig):
    """A shot's camera: per-frame poses from render/camera_track.py (<sim>/camera/<shot>.json).
    Between the path's frames (e.g. the motion-blur neighbours of a shot that uses every second
    frame) and past its ends the pose is extended linearly, so the camera blurs as it moves."""

    def __init__(self, cfg, path):
        super().__init__(cfg)
        order = np.argsort(path["frames"])
        self.frames = np.asarray(path["frames"], float)[order]
        self.values = {k: np.asarray(path[k], float)[order] for k in ("location", "target", "lens", "focus")}
        if path["fstop"] > 0:
            self.obj.data.dof.use_dof = True
            self.obj.data.dof.aperture_fstop = path["fstop"]
        else:
            self.obj.data.dof.use_dof = False

    def at(self, key, frame):
        v, f = self.values[key], self.frames
        if len(f) == 1:
            return v[0]
        k = int(np.clip(np.searchsorted(f, frame), 1, len(f) - 1))
        return v[k - 1] + (v[k] - v[k - 1]) * ((frame - f[k - 1]) / (f[k] - f[k - 1]))

    def pose(self, frame):
        loc, tgt = Vector(self.at("location", frame)), Vector(self.at("target", frame))
        self.obj.location = loc
        self.obj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        self.obj.data.lens = float(self.at("lens", frame))
        self.obj.data.dof.focus_distance = float(self.at("focus", frame))
