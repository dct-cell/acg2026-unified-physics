"""Camera paths of shots (render/camera_track.py): a tracked free fall stays centred, with no lag.

Run:  .venv/bin/python tests/test_camera_track.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from render.camera_track import keyed, shot_path, zero_phase  # noqa: E402

FPS, G = 60.0, 9.81
SENSOR_H = 36.0 * 9 / 16  # mm, a 36 mm wide sensor at 16:9


def falling_ball(frames, z0=1.2, v0=-0.5, enters=0.25):
    """A frame's data: a blob of water falling freely, gone below `enters` (into the tub)."""
    rng = np.random.default_rng(0)
    blob = rng.normal(scale=0.02, size=(400, 3))

    def load(f):
        t = f / FPS
        z = z0 + v0 * t - 0.5 * G * t * t
        x = blob + np.array([0.1, 0.0, z])
        return {"fluid_x": x if z > enters else x[:10]}  # in the tub: too few particles above
    return load


def frame_offset(path, centre, k):
    """Where `centre` appears in frame k, in frame heights from the middle (vertical, horizontal)."""
    loc, tgt = np.array(path["location"][k]), np.array(path["target"][k])
    fwd = (tgt - loc) / np.linalg.norm(tgt - loc)
    right = np.cross(fwd, (0, 0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = centre - loc
    scale = path["lens"][k] / SENSOR_H / (d @ fwd)  # frame heights per metre at that depth
    return (d @ up) * scale, (d @ right) * scale


def test_tracked_fall():
    frames = list(range(0, 46))  # 0.75 s: from 1.2 m down, gone below 0.25 m after ~0.4 s
    load = falling_ball(frames)
    shot = {"name": "fall", "frames": "0:46", "focus": "subject",
            "camera": {"mode": "track", "subject": {"fluid_above": 0.25}, "offset": (0.0, -1.0, 0.1),
                       "lens": 50, "smooth": 0.03, "fstop": 2.8}}
    path = shot_path(shot, frames, {"fps": FPS}, load)
    seen = [f for f in frames if load(f)["fluid_x"].shape[0] > 50]
    worst = 0.0
    for k, f in enumerate(seen):
        centre = load(f)["fluid_x"].mean(0)
        v, h = frame_offset(path, centre, k)
        worst = max(worst, abs(v), abs(h))
    # untracked smoothstep keys between the first and last pose (the old camera) for comparison
    z = [load(f)["fluid_x"].mean(0) for f in (seen[0], seen[-1])]
    keys = [{"frame": seen[0], "location": z[0] + (0, -1.0, 0.1), "target": z[0], "lens": 50},
            {"frame": seen[-1], "location": z[1] + (0, -1.0, 0.1), "target": z[1], "lens": 50}]
    old = {"location": keyed(keys, seen, "location").tolist(), "target": keyed(keys, seen, "target").tolist(),
           "lens": [50.0] * len(seen)}
    worst_old = max(abs(frame_offset(old, load(f)["fluid_x"].mean(0), k)[0]) for k, f in enumerate(seen))
    print(f"tracked fall: subject at most {worst:.3f} frame heights off centre (smoothstep keys: {worst_old:.3f})")
    assert worst < 0.02, worst
    assert worst_old > 5 * worst
    # after the ball is gone the camera does not stop dead: it slows down within `ease` (0.05 s)
    loc = np.array(path["location"])
    speed = np.linalg.norm(np.diff(loc, axis=0), axis=1) * FPS
    k = len(seen) - 1
    assert speed[k] > 3.0 and abs(speed[k + 1] / speed[k] - np.exp(-1 / FPS / 0.05)) < 0.05
    v_last = 0.5 + G * seen[-1] / FPS  # the ball's speed when it was last seen
    assert speed[-1] < 0.01 * speed[k] and np.linalg.norm(loc[-1] - loc[k]) < v_last * 0.05
    assert path["fstop"] == 2.8 and abs(path["focus"][0] - np.hypot(1.0, 0.1)) < 0.01


def test_smoothing():
    t = np.arange(40) / FPS
    line = np.stack([0.3 * t, -2.0 * t, 1.0 + 0.0 * t], 1)
    assert np.abs(zero_phase(t, line, 0.05) - line).max() < 1e-9  # uniform motion: exact, also at the ends
    fall = np.stack([0 * t, 0 * t, -0.5 * G * t * t], 1)
    err = np.abs(zero_phase(t, fall, 0.03) - fall).max()
    assert err < 0.03 ** 2 * G, err  # interior bias sigma^2 g / 2, a little more at the ends
    noisy = line + np.random.default_rng(1).normal(scale=0.002, size=line.shape)
    assert np.abs(zero_phase(t, noisy, 0.05) - line).std() < 0.5 * 0.002  # jitter is smoothed out
    gaps = line.copy()
    gaps[:5] = np.nan
    gaps[12:15] = np.nan
    gaps[30:] = np.nan
    held = zero_phase(t, gaps, 0.0, ease=0.0)
    assert np.allclose(held[:5], line[5]) and np.allclose(held[30:], line[29]) and np.allclose(held[12:15], line[12:15])
    eased = zero_phase(t, gaps, 0.05, ease=0.05)
    assert np.abs(eased[5:30] - line[5:30]).max() < 1e-9  # bridged by the fitted line
    assert np.allclose(eased[4], line[5] - (line[6] - line[5]) * 0.05 * FPS * (1 - np.exp(-1 / FPS / 0.05)))
    print(f"smoothing ok (free-fall bias {err * 1000:.1f} mm)")


if __name__ == "__main__":
    test_smoothing()
    test_tracked_fall()
    print("camera track ok")
