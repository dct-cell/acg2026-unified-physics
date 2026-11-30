"""Camera paths of the shots in a scene's render settings, computed from the simulation.

A shot ("shots" in the render settings, render/blender/acgblend/settings.py) has a camera of mode
  static   {"location", "target", "lens"}
  keys     {"keys": [{"frame", "location", "target", "lens"}]}: smoothstep between key poses
  track    {"subject", "offset" or "location", "aim", "lens", "smooth", "ease"}: the camera follows a
           subject of the simulation, at `offset` from it (a crane; or "offset_keys": [{"frame",
           "offset"}]) or from a fixed `location` (pan and tilt), looking at subject + `aim`.
           Subjects: {"fluid_above": z} (the water higher than z, e.g. a falling ball of water; it
           counts as gone once less than "min_share" (0.5) of its largest amount is left above z),
           {"rigid": name}, {"cloth": index}. The subject's path is smoothed over `smooth` seconds
           looking both ways in time (zero_phase: no lag behind a falling ball); where the subject
           is missing the camera eases in or out (time constant `ease`) instead of stopping dead.
Every shot gets the same output, <sim>/camera/<shot>.json: per frame location, target, lens and
focus distance (the camera's distance to its target, or to the subject with "focus": "subject"),
and the hash of the shot it was made for (the renderer refuses a path made for another version).

    python render/camera_track.py out/balloon
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from acgsim.config import digest  # noqa: E402


def smoothstep(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def keyed(keys, frames, field):
    """Values of `field` in a list of {"frame", field} keys at `frames` (smoothstep in between)."""
    kf = np.array([k["frame"] for k in keys], float)
    vals = np.array([k[field] for k in keys], float)
    out = []
    for f in frames:
        if f <= kf[0] or len(kf) == 1:
            out.append(vals[0])
        elif f >= kf[-1]:
            out.append(vals[-1])
        else:
            j = int(np.searchsorted(kf, f))
            t = smoothstep((f - kf[j - 1]) / (kf[j] - kf[j - 1]))
            out.append(vals[j - 1] + (vals[j] - vals[j - 1]) * t)
    return np.asarray(out)


def line_fit(t, ts, ps, sigma):
    """Position and velocity at times t of straight lines fitted to the samples (ts, ps) with
    Gaussian weights of width sigma around each t."""
    dt = ts[None, :] - t[:, None]
    w = np.exp(-0.5 * (dt / sigma) ** 2)
    s0, s1, s2 = w.sum(1)[:, None], (w * dt).sum(1)[:, None], (w * dt * dt).sum(1)[:, None]
    p0, p1 = w @ ps, (w * dt) @ ps
    det = s0 * s2 - s1 * s1
    return (s2 * p0 - s1 * p1) / det, (s0 * p1 - s1 * p0) / det


def zero_phase(times, path, sigma, ease=0.05):
    """Smoothing of a sampled path that looks both ways in time: at every sample a straight line
    fitted to its neighbourhood (line_fit). Uniform motion comes out unchanged, also at the ends of
    the shot where the window is one-sided (a plain Gaussian average would lag there), and a free
    fall is off by only sigma^2 g / 2. NaN samples (subject not seen) are bridged by straight lines;
    before the subject appears and after it is gone the camera moves on with its velocity there,
    which decays with time constant `ease` (seconds), so it neither starts nor stops with a jerk."""
    t, path = np.asarray(times, float), np.asarray(path, float)
    seen = ~np.isnan(path[:, 0])
    if not seen.any():
        raise ValueError("the subject is never seen in this shot")
    ts, ps = t[seen], path[seen]
    if sigma > 0 and len(ts) >= 3:
        ps, vs = line_fit(ts, ts, ps, sigma)
    else:
        vs = np.gradient(ps, ts, axis=0) if len(ts) >= 2 else np.zeros_like(ps)
    out = np.stack([np.interp(t, ts, ps[:, k]) for k in range(3)], 1)
    for side, k in ((t < ts[0], 0), (t > ts[-1], -1)):
        if ease > 0 and side.any():
            dt = t[side] - ts[k]
            out[side] = ps[k] + vs[k] * (np.sign(dt) * ease * (1.0 - np.exp(-np.abs(dt) / ease)))[:, None]
    return out


def subject_sample(fr, meta, subject):
    """The subject's position in a frame and how much of it there is (particles; 1 for a body)."""
    if "fluid_above" in subject:
        x = fr["fluid_x"]
        x = x[x[:, 2] > subject["fluid_above"]]
        return (x.mean(0) if len(x) else np.full(3, np.nan)), len(x)
    if "rigid" in subject:
        k = [b["name"] for b in meta["rigids"]].index(subject["rigid"])
        return fr["rigid_com"][k].astype(float), 1
    if "cloth" in subject:
        return fr[f"cloth{subject['cloth']}_x"].mean(0).astype(float), 1
    raise ValueError(f"unknown subject {subject}")


CAMERA_KEYS = {  # what a shot's camera may set, per mode (anything else is a typo)
    "static": {"mode", "location", "target", "lens", "fstop"},
    "keys": {"mode", "keys", "fstop"},
    "track": {"mode", "subject", "offset", "offset_keys", "location", "aim", "lens", "lens_keys", "smooth", "ease",
              "fstop"},
}


def shot_path(shot, frames, meta, load):
    """Per-frame location, target, lens, focus of a shot; `load(frame)` gives a frame's data."""
    cam = shot["camera"]
    mode = cam.get("mode", "static")
    if mode not in CAMERA_KEYS:
        raise ValueError(f"shot {shot['name']}: unknown camera mode {mode}")
    unknown = set(cam) - CAMERA_KEYS[mode]
    if unknown:
        raise ValueError(f"shot {shot['name']}: unknown camera settings {sorted(unknown)} for mode {mode}")
    n = len(frames)
    if mode == "static":
        loc = np.tile(np.asarray(cam["location"], float), (n, 1))
        tgt = np.tile(np.asarray(cam["target"], float), (n, 1))
        lens = np.full(n, float(cam["lens"]))
    elif mode == "keys":
        loc, tgt, lens = (keyed(cam["keys"], frames, k) for k in ("location", "target", "lens"))
    elif mode == "track":
        times = np.array([f / meta["fps"] for f in frames])
        samples = [subject_sample(load(f), meta, cam["subject"]) for f in frames]
        raw = np.array([p for p, _ in samples], float)
        amount = np.array([a for _, a in samples], float)
        raw[amount < cam["subject"].get("min_share", 0.5) * amount.max()] = np.nan
        subj = zero_phase(times, raw, cam.get("smooth", 0.03), cam.get("ease", 0.05))
        if "location" in cam:
            loc = np.tile(np.asarray(cam["location"], float), (n, 1))
        elif "offset_keys" in cam:
            loc = subj + keyed(cam["offset_keys"], frames, "offset")
        else:
            loc = subj + np.asarray(cam["offset"], float)
        tgt = subj + np.asarray(cam.get("aim", (0.0, 0.0, 0.0)), float)
        lens = keyed(cam["lens_keys"], frames, "lens") if "lens_keys" in cam else np.full(n, float(cam["lens"]))
    focus = np.linalg.norm(tgt - loc, axis=1)
    if shot.get("focus") == "subject" and mode == "track":
        focus = np.linalg.norm(subj - loc, axis=1)
    return {"shot": digest(shot), "frames": [int(f) for f in frames], "location": loc.tolist(),
            "target": tgt.tolist(), "lens": lens.tolist(), "focus": focus.tolist(),
            "fstop": float(cam.get("fstop", 0.0))}


def main():
    import argparse

    from acgsim.config import parse_frames
    from acgsim.export import frame_files, load_frame, load_meta

    ap = argparse.ArgumentParser(description="Camera paths of a scene's shots")
    ap.add_argument("sim_dir")
    ap.add_argument("--shots", nargs="*", default=None, help="names (default: all)")
    ap.add_argument("--look", nargs="*", default=[], help="look files, as for the renderer (they may change shots)")
    ap.add_argument("--set", nargs="*", default=[], help="single render settings, as for the renderer")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "render" / "blender"))
    from acgblend.settings import resolve

    sim = Path(args.sim_dir)
    meta = load_meta(sim)
    files = frame_files(sim)
    cfg = resolve(meta.get("render", {}), args.look, args.set)
    shots = [s for s in cfg["shots"] if not args.shots or s["name"] in args.shots]
    out = sim / "camera"
    out.mkdir(exist_ok=True)
    for shot in shots:
        frames = [f for f in parse_frames(shot["frames"]) if f in files]
        path = shot_path(shot, frames, meta, lambda f: load_frame(files[f]))
        (out / f"{shot['name']}.json").write_text(json.dumps(path))
        print(f"[camera] {shot['name']}: {len(frames)} frames ({shot['camera'].get('mode', 'static')})")


if __name__ == "__main__":
    main()
