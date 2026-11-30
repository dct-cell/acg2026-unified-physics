"""Sound: generators, recordings and the events found in simulation frames (audio/).

Run:  .venv/bin/python tests/test_audio.py

1. a bubble rings at its Minnaert frequency (3.26 / radius); rendered at four times the output rate
   (pitch 1/4) it plays two octaves lower and four times longer, and a recording slowed down the same
   way too
2. a recording of several hits is cut into the hits (the weak one left out)
3. events, on frames made up for the purpose: a sheet of water landing on a pool is one impact, at
   the right time and place, on water, while water stopping as hard inside the pool is (next to)
   silent; water pouring from an emitter is the pour; a body
   bouncing on the deck is a hit on the deck; triangles torn within 30 ms are one tear; a fast cloth
   that stops dead snaps; a pinned corner that comes loose slips, and clinks on the deck
4. the mix: a 997 Hz sine at -20 dBFS in both channels reads -20.0 LUFS (ITU-R BS.1770); the limiter
   keeps every (4x oversampled) peak under its ceiling; an event lands where the edit shows its
   frame, pitched down with the slow motion; a sound on the camera's left is louder on the left, one
   out of the picture is quieter; a crossfade fades one shot's sound out as the next fades in
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acgsim.scene import PLANE  # noqa: E402
from audio import synth  # noqa: E402
from audio.events import Detector  # noqa: E402
from audio.library import split_hits, varispeed  # noqa: E402
from audio import mix  # noqa: E402
from render.edit import Edit  # noqa: E402

SR = synth.SR


def peak_hz(x, sr=SR):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 18))
    return np.argmax(spec) * sr / (1 << 18)


def test_pitch():
    rng = np.random.default_rng(0)
    a = 0.001
    real = synth.bubble(SR, a, rng, rise=0.0)
    slow = synth.bubble(SR * 4, a, rng, rise=0.0)
    f_real, f_slow = peak_hz(real), peak_hz(slow)
    print(f"bubble of 1 mm: {f_real:.0f} Hz (Minnaert {synth.minnaert(a):.0f}); at 1/4 pitch {f_slow:.0f} Hz, "
          f"{len(slow) / len(real):.2f}x as long")
    assert abs(f_real / synth.minnaert(a) - 1) < 0.01 and abs(f_slow / f_real - 0.25) < 0.01
    assert abs(len(slow) / len(real) - 4.0) < 0.01
    tone = np.sin(2 * np.pi * 1000.0 * np.arange(SR) / SR).astype(np.float32)
    played = varispeed(tone, SR * 2)  # played at SR: half speed
    print(f"recording at half speed: {peak_hz(played):.0f} Hz, {len(played) / SR:.2f} s")
    assert abs(peak_hz(played) - 500.0) < 2.0 and abs(len(played) / SR - 2.0) < 0.01
    assert len(synth.bubble(SR, 0.0001, rng)) == 0, "a bubble above the Nyquist frequency is left out"
    print("pitch ok")


def test_hits():
    rng = np.random.default_rng(1)
    x = np.zeros(SR * 2, np.float32)
    for start, gain in ((0.1, 1.0), (0.6, 0.5), (1.1, 0.01), (1.5, 0.8)):  # the third one is 40 dB down
        burst = synth.noise_burst(SR, 0.08, 500.0, 5000.0, rng) * gain
        s = int(start * SR)
        x[s:s + len(burst)] += burst / np.abs(burst).max() * gain
    hits = split_hits(x)
    print(f"hits: {len(hits)}, lengths {[round(len(h) / SR, 3) for h in hits]} s")
    assert len(hits) == 3 and all(0.03 < len(h) / SR < 0.3 for h in hits)
    assert all(abs(np.abs(h).max() - 1.0) < 1e-6 for h in hits)
    print("hits ok")


def lattice(nx, ny, nz, corner, spacing=0.004):
    g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3)
    return (g * spacing + np.asarray(corner)).astype(np.float32)


def test_events():
    r, fps = 0.002, 240.0
    meta = {"radius": r, "fps": fps, "rigids": [{"name": "duck", "density": 250.0, "vertices": [[0, 0, -0.02], [0, 0, 0.02]]}],
            "cloths": [{"name": "sheet", "triangles": [[0, 1, 2], [1, 2, 3], [2, 3, 4]], "pinned": [4]}],
            "colliders": [{"name": "deck", "kind": PLANE, "a": (0, 0, 0), "b": (0, 0, 1)}]}
    pool = lattice(16, 16, 8, (-0.03, -0.03, 0.272))   # still water, its surface at z = 0.3
    sheet = lattice(7, 7, 1, (-0.012, -0.012, 0.304))  # lands on it at 3 m/s at t_hit (resting at 0.304)
    inner = np.flatnonzero(np.all(np.abs(pool[:, :2]) < 0.013, axis=1) & (pool[:, 2] > 0.279) & (pool[:, 2] < 0.29))
    det = Detector(meta)
    t_hit, t_inner, t_bounce, t_tear, t_slip = 0.05, 0.08, 0.1, 0.12, 0.4
    times = np.arange(1, 200) / fps
    for f, t in enumerate(times):
        lift = 3.0 * max(t_hit - t, 0.0)
        x = np.concatenate([pool, sheet + [0, 0, lift]])
        v = np.zeros_like(x)
        v[len(pool):, 2] = -3.0 if t < t_hit else 0.0
        v[inner, 0] = 3.0 if t < t_inner else 0.0  # water inside the pool stopping as hard: no sound
        ids = np.arange(len(x), dtype=np.int32)
        if t > 0.15:  # an emitter lets go of a stream that lands at once (young water losing its speed)
            stream = lattice(3, 3, 1, (0.5, 0.0, 0.3))
            x = np.concatenate([x, stream])
            v = np.concatenate([v, np.zeros_like(stream) if f % 2 else np.tile([0, 0, -2.5], (9, 1))])
            ids = np.concatenate([ids, np.arange(5000 + 9 * (f // 2), 5000 + 9 * (f // 2) + 9)]).astype(np.int32)
        # the duck falls onto the deck and bounces at t_bounce (z = 0.02: its bottom on the deck)
        tb = t - t_bounce
        z_duck = 0.02 + (1.0 * -tb - 0.5 * 9.81 * tb * tb if tb < 0 else 0.8 * tb - 0.5 * 9.81 * tb * tb)
        # the sheet: 5 vertices, triangles torn at t_tear and 10 ms later; moves at 5 m/s until 0.13 s, then
        # stops dead; vertex 4 is pinned at (1, 0, 0.5) until t_slip, then falls onto the deck
        alive = np.array([t < t_tear, t < t_tear + 0.01, True])
        cv = np.full((5, 3), 5.0 if t < 0.13 else 0.0, np.float32)
        cx = np.array([[2, 0, 1], [2.1, 0, 1], [2, 0.1, 1], [2.1, 0.1, 1], [1, 0, 0.5]], np.float32)
        if t > t_slip:
            cx[4, 2] = max(0.5 - 0.5 * 9.81 * (t - t_slip) ** 2, 0.0)
        fr = {"time": t, "fluid_x": x.astype(np.float32), "fluid_v": v.astype(np.float16), "fluid_id": ids,
              "rigid_com": np.array([[0.8, 0.0, max(z_duck, 0.02)]], np.float32),
              "rigid_R": np.eye(3, dtype=np.float32)[None], "cloth0_x": cx, "cloth0_v": cv.astype(np.float16),
              "cloth0_alive": alive}
        det.add(f, fr)
    ev = det.finish()
    impacts, pour = ([dict(zip(ev[k]["columns"], row)) for row in ev[k]["rows"]] for k in ("impacts", "pour"))
    print(f"impacts {[(round(i['t'], 3), round(i['z'], 3), round(i['power'], 2), i['surface']) for i in impacts]}")
    print(f"pour rows {len(pour)}, hits {ev['hits']}, tears {ev['tears']}, snaps {ev['snaps']}, "
          f"slips {ev['slips']}, clinks {ev['clinks']}")
    landing = [i for i in impacts if abs(i["t"] - t_hit) <= 1.0 / fps]
    assert len(landing) == 1 and landing[0]["surface"] == "water" and abs(landing[0]["z"] - 0.304) < 0.01
    lost = len(sheet) * 1000 * (2 * r) ** 3 * (0.5 * 3.0 ** 2 + 9.81 * 3.0 / fps)  # kinetic + its last fall
    assert abs(landing[0]["energy"] - landing[0]["power"] / fps) < 1e-9
    share = landing[0]["energy"] / lost
    print(f"the landing's power is {share:.2f} of the energy the sheet lost (the part at the surface)")
    assert 0.3 < share <= 1.0
    inside = sum(i["power"] for i in impacts if abs(i["t"] - t_inner) <= 1.0 / fps)
    assert inside < 0.05 * landing[0]["power"], "water stopping inside the water makes (next to) no sound"
    assert len(pour) > 10 and all(abs(p["x"] - 0.504) < 0.01 for p in pour), "the stream is the pour, not impacts"
    duck = [h for h in ev["hits"] if h["body"] == "duck"]  # it lands, bounces and lands again
    assert duck[0]["surface"] == "deck" and abs(duck[0]["t"] - t_bounce) <= 1.5 / fps
    assert duck[0]["material"] == "rubber" and duck[0]["dv"] > 1.0 > duck[1]["dv"]
    assert abs(duck[0]["mass"] - 250.0 * 2 * (2 * r) ** 3) < 1e-9  # its two particles of 250 kg/m^3
    assert len(ev["tears"]) == 1 and ev["tears"][0]["count"] == 2 and abs(ev["tears"][0]["t"] - t_tear) <= 1.0 / fps
    assert len(ev["snaps"]) == 1 and abs(ev["snaps"][0]["t"] - 0.13) <= 2.0 / fps
    assert len(ev["slips"]) == 1 and abs(ev["slips"][0]["t"] - t_slip) <= 2.0 / fps
    assert len(ev["clinks"]) == 1 and ev["clinks"][0]["x"][2] < 0.02
    print("events ok")


def test_mix():
    t = np.arange(SR * 5) / SR
    sine = 0.1 * np.sin(2 * np.pi * 997.0 * t)
    level = mix.loudness(np.stack([sine, sine], 1))
    print(f"997 Hz at -20 dBFS: {level:.2f} LUFS")
    assert abs(level + 20.0) < 0.05
    rng = np.random.default_rng(3)
    loud = np.stack([rng.standard_normal(SR), rng.standard_normal(SR)], 1) * 0.8
    limited = mix.limit(loud)
    over = np.abs(mix.signal.resample_poly(limited, 4, 1, axis=0)).max()
    print(f"limiter: peak {20 * np.log10(over):.2f} dBFS (ceiling -1)")
    assert over <= mix.PEAK * 1.001
    # an edit: shot "a" plays frames 0..59 at 30 fps of a 480 fps simulation (16x slow motion), shot "b"
    # plays 0..58 every second frame (8x), crossfading into "a" for 0.5 s
    edit = Edit("sim", 480.0, 30.0, [{"name": "a", "frames": list(range(60)), "fade": 0.0},
                                     {"name": "b", "frames": list(range(0, 60, 2)), "fade": 0.5}])
    cam = mix.Camera({"frames": [0, 60], "location": [[0, -1, 0], [0, -1, 0]], "target": [[0, 0, 0], [0, 0, 0]],
                      "lens": [36.0, 36.0]})
    a = mix.ShotTrack(edit.shots[0], edit, cam, 0.5)
    when, pitch = a.place((30 + 1) / 480.0)  # frame 30
    print(f"frame 30 in shot a: {when:.3f} s, pitch {pitch:.3f}; shot b starts at {edit.shots[1]['start']:.2f} s")
    assert abs(when - 1.0) < 1e-9 and abs(pitch - 0.25) < 1e-9  # 16x slow: two octaves down
    assert abs(edit.shots[1]["start"] - (2.0 - 0.5)) < 1e-9 and abs(edit.length - 2.5) < 1e-9
    left, right = cam.gains(30, (-0.2, 0.0, 0.0))
    far_left, _ = cam.gains(30, (-3.0, 0.0, 0.0))
    print(f"a sound left of the middle: L {left:.2f} R {right:.2f}; out of the picture: L {far_left:.3f}")
    assert left > 1.5 * right and far_left < 0.3 * left
    # a click at frame 50 of the simulation: shot a shows it at 50/30 s, shot b at 1.5 + 25/30 s
    events = {"times": [], **{k: {"columns": cols, "rows": []} for k, cols in
                              (("impacts", ["t", "x", "y", "z", "power", "energy", "mass", "speed", "surface"]),
                               ("pour", ["t", "x", "y", "z", "power", "energy", "mass", "speed", "surface"]),
                               ("bubbles", ["t", "x", "y", "z", "radius", "weight"]),
                               ("drops", ["t", "x", "y", "z", "speed", "solid", "weight"]))},
              "hits": [{"t": 51 / 480.0, "x": [0, 0, 0], "body": "b", "material": "metal", "dv": 2.0, "mass": 1.0,
                        "surface": "deck"}],
              "tears": [], "snaps": [], "slips": [], "clinks": [], "flights": {}}
    cfg = {"audio": {"pitch": 0.5, "gains": {}, "ambience": False, "materials": {}}}

    class NoRecordings:
        def hit(self, key, rng): return None
        def bed(self, key): return None

    out, garden = mix.soundtrack(edit, events, cfg, {"a": cam, "b": cam}, NoRecordings())
    from scipy import ndimage

    env = ndimage.maximum_filter1d(np.abs(out).max(1), int(0.005 * SR))
    rising = np.flatnonzero((env[1:] > 0.05) & (env[:-1] <= 0.05)) / SR
    onsets = [o for k, o in enumerate(rising) if k == 0 or o - rising[k - 1] > 0.1]
    print(f"the hit sounds at {[round(o, 3) for o in onsets]} s (expected {50 / 30:.3f} and {1.5 + 25 / 30:.3f})")
    assert garden is None and len(onsets) == 2
    assert abs(onsets[0] - 50 / 30) < 0.01 and abs(onsets[1] - (1.5 + 25 / 30)) < 0.01
    print("mix ok")


if __name__ == "__main__":
    test_pitch()
    test_hits()
    test_events()
    test_mix()
