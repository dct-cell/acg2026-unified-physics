"""The soundtrack of a clip: the events of its simulation, placed where the edited picture shows them,
slowed down with it and panned by its camera, over the garden; muxed into the clip.

    python audio/mix.py renders/balloon_final.edit.json      writes renders/balloon_final.wav and
                                                            muxes it into renders/balloon_final.mp4

Every shot of the edit (render/edit.py) shows simulation frames F, one per video frame. An event at
simulation frame f (F[j] <= f < F[j+1]) sounds at start + (j + (f - F[j]) / (F[j+1] - F[j])) / fps,
where the picture runs s = sim_fps / (fps (F[j+1] - F[j])) times slower than reality; the sound is
then played pitch = s^-p times as fast (p = render settings audio.pitch, 0.5: 16x slow motion sounds
two octaves lower and four times longer; see audio/synth.py for how). Replays sound again.
  where   panned by the event's place in the shot's camera (x in the frame, equal power), quieter
          with distance (1/d, 1 at 1 m) and 12 dB quieter out of the picture (what is not seen is
          barely heard)
  loud    as the mechanical energy it dissipates: amplitude (E / 1 J)^0.4 (impacts and the pour per
          frame, drops by their kinetic energy, bodies 1/2 m dv^2); bubbles share the energy of the
          splashes of their frame (they are air those splashes trapped), bigger ones more (a^2), all
          but the pour's (which are in its own sound); short sounds come at a peak of 1, continuous
          ones (the pour) at an RMS of 1; LEVELS per kind (render settings audio.gains adds dB) for
          how well each radiates
  what    recordings (audio/library.py) for the pop, the snap-back, big splashes, ducks plopping in,
          the ring, the pour and the garden when they are there, else audio/synth.py
  shots   crossfades fade the sound with the picture; at a cut the sounds of the shot ring on for
          up to TAIL seconds into the next
  garden  the ambience runs through the clip at GARDEN_LUFS, lower and darker in slow motion
  master  the events at -16 LUFS integrated (ITU-R BS.1770-4) with the garden, peaks limited to
          -1 dBFS, 48 kHz stereo, AAC 256 kb/s in the MP4
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from audio import synth  # noqa: E402
from audio.library import Library, varispeed  # noqa: E402

SR = synth.SR
TAIL = 0.4              # s a shot's sounds ring on past a cut
TARGET_LUFS = -16.0
GARDEN_LUFS = -34.0     # the ambience, under the events
PEAK = 10 ** (-1.0 / 20)  # -1 dBFS
LEVELS = {  # dB: how well each kind radiates, relative to splashes of the same energy; the pop (a water
    # balloon stores ~10 J and lets it go in ~5 ms), the snap, the slip, the clink and the whoosh have
    # no energy of their own here and sit where they belong in the scene (balanced on balloon and backyard)
    "impacts": 0.0, "pour": -15.0, "bubbles": -6.0, "drops": 0.0, "hits": 0.0, "pop": 4.0, "snap": 10.0,
    "slip": 0.0, "clink": -10.0, "whoosh": -10.0, "garden": 0.0,
}
E_REF = 1.0             # J: an event dissipating this much sounds at its kind's level ...
LOUDNESS = 0.4          # ... and one with energy E at (E / E_REF)^0.4 of it (gently compressed)
DROP_MASS = 4.2e-6      # kg: a drop of spray 1 mm across
POUR_TIME = 1.0 / 30.0  # s: the pour sounds as loud as the energy it dissipates in this time
BIG_SPLASH = 50.0       # W: a splash this strong is given a recording (one per splash)
MIN_IMPACT = 0.5        # W: weaker impacts are left out (the solver's own small splashes)
WHOOSH_SPEED = 4.0      # m/s: darts faster than this whoosh (a thin fast body; a falling toy does not)
KNOCK = 6.0             # dB: a body knocking on a solid radiates better than one splashing
SLOW = 1.5              # shots slower than this are "slow motion" for the garden


# -------------------------------------------------------------------------------------------- level
def k_weighted(x):
    """The K-weighting of ITU-R BS.1770 at 48 kHz (a high shelf, then a high-pass)."""
    x = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285],
                       [1.0, -1.69065929318241, 0.73248077421585], x, axis=0)
    return signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], x, axis=0)


def loudness(x, sr=SR):
    """Integrated loudness (LUFS) of a (n, channels) signal at 48 kHz, ITU-R BS.1770-4: mean square of
    the K-weighted channels in 400 ms blocks (75 % overlap), gated at -70 LUFS and then 10 LU below
    the mean of the blocks left."""
    assert sr == 48000, "the K-weighting coefficients are for 48 kHz"
    y = k_weighted(np.asarray(x, np.float64).reshape(len(x), -1)) ** 2
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if len(y) < block:
        return -np.inf
    c = np.cumsum(np.vstack([np.zeros((1, y.shape[1])), y]), axis=0)
    starts = np.arange(0, len(y) - block + 1, hop)
    z = (c[starts + block] - c[starts]).sum(1) / block  # summed over channels (gain 1 each)
    lufs = -0.691 + 10 * np.log10(np.maximum(z, 1e-20))
    z = z[lufs > -70.0]
    if not len(z):
        return -np.inf
    rel = -0.691 + 10 * np.log10(z.mean()) - 10.0
    z = z[-0.691 + 10 * np.log10(z) > rel]
    return -0.691 + 10 * np.log10(z.mean())


def limit(x, ceiling=PEAK, window=0.005, sr=SR):
    """Peaks (of the 4x oversampled signal, close to true peaks) brought under the ceiling by a gain that
    never overshoots: the needed gain's minimum over a window, smoothed by a box of the same width (0.2 dB
    to spare: the gain itself bends the waveform between samples a little)."""
    over = np.abs(signal.resample_poly(x, 4, 1, axis=0)).reshape(len(x), 4, -1).max(axis=(1, 2))
    need = np.minimum(1.0, ceiling * db(-0.2) / np.maximum(over, 1e-12))
    w = max(1, int(window * sr))
    gain = ndimage.uniform_filter1d(ndimage.minimum_filter1d(need, w), w)
    return x * gain[:, None]


def master(events, garden=None):
    """The events at TARGET_LUFS plus the garden (at its own level), peaks under PEAK."""
    level = loudness(events)
    x = events * db(TARGET_LUFS - level) if np.isfinite(level) else events
    if garden is not None:
        x = x + garden[:len(x)]
    for _ in range(2):  # limiting lowers the loudness a little: correct once more
        x = limit(x)
        level = loudness(x)
        if np.isfinite(level) and abs(level - TARGET_LUFS) > 0.2:
            x = x * db(TARGET_LUFS - level)
    return limit(x).astype(np.float32)


# -------------------------------------------------------------------------------------------- place
class Camera:
    """Where a shot's camera sees a point, per simulation frame: from the shot's camera path
    (render/camera_track.py), else the scene's camera (render settings camera, camera_keys)."""

    def __init__(self, path=None, cfg=None):
        if path:
            self.frames = np.asarray(path["frames"], float)
            self.loc, self.tgt, self.lens = (np.asarray(path[k], float) for k in ("location", "target", "lens"))
        else:
            keys = cfg["camera_keys"] or [{"frame": 0, **{k: cfg["camera"][k] for k in ("location", "target", "lens")}}]
            self.frames = np.array([k["frame"] for k in keys], float)
            self.loc = np.array([k["location"] for k in keys], float)
            self.tgt = np.array([k["target"] for k in keys], float)
            self.lens = np.array([k["lens"] for k in keys], float)

    def pose(self, frame):
        if len(self.frames) == 1:
            return self.loc[0], self.tgt[0], self.lens[0]
        a = lambda v: np.array([np.interp(frame, self.frames, v[:, k]) for k in range(v.shape[1])])  # noqa: E731
        return a(self.loc), a(self.tgt), np.interp(frame, self.frames, self.lens)

    def gains(self, frame, x):
        """(left, right) gains of a sound at x: equal-power pan by its place across the frame, 1/d."""
        loc, tgt, lens = self.pose(frame)
        fwd = (tgt - loc) / np.linalg.norm(tgt - loc)
        right = np.cross(fwd, (0.0, 0.0, 1.0))
        right /= max(np.linalg.norm(right), 1e-9)
        up = np.cross(right, fwd)
        d = np.asarray(x, float) - loc
        depth = max(d @ fwd, 0.05)
        across = (d @ right) / depth * lens / 36.0  # frame widths from the middle
        high = (d @ up) / depth * lens / 36.0
        pan = np.clip(1.6 * across, -0.8, 0.8)
        gain = min(1.0 / max(np.linalg.norm(d), 0.25), 4.0)
        outside = max(abs(across) - 0.5, abs(high) - 0.5 * 9 / 16, 0.0 if d @ fwd > 0 else 1.0)
        gain *= db(-12.0 * min(outside / 0.15, 1.0))  # fades out over 15 % of a frame past the edge
        return gain * np.cos((pan + 1) * np.pi / 4) * np.sqrt(2), gain * np.sin((pan + 1) * np.pi / 4) * np.sqrt(2)


def db(level):
    return 10 ** (level / 20)


def amp(energy):
    """Amplitude of a sound for the energy (J) its event dissipates."""
    return (max(float(energy), 0.0) / E_REF) ** LOUDNESS


# -------------------------------------------------------------------------------------------- shots
class ShotTrack:
    """The sound of one shot, on its own time line (seconds from the shot's start)."""

    def __init__(self, shot, edit, camera, pitch_exp):
        self.frames = np.asarray(shot["frames"], float)
        self.fps, self.sim_fps = edit.fps, edit.sim_fps
        self.camera, self.p = camera, pitch_exp
        self.duration = shot["duration"]
        self.buf = np.zeros((int((self.duration + TAIL + 3.0) * SR), 2), np.float32)

    def place(self, t):
        """Shot time (s) and pitch for an event at simulated time t, or None outside the shot."""
        f = t * self.sim_fps - 1.0  # frame f is the state at (f + 1) / sim_fps
        F = self.frames
        if f < F[0] or f > F[-1]:
            return None
        j = min(int(np.searchsorted(F, f, side="right")) - 1, len(F) - 2) if len(F) > 1 else 0
        if len(F) == 1:
            return 0.0, 1.0
        step = F[j + 1] - F[j]
        when = (j + (f - F[j]) / step) / self.fps
        slowdown = self.sim_fps / (self.fps * step)
        return when, slowdown ** -self.p

    def add(self, sound, when, x, frame_time, gain=1.0):
        """Mix a mono sound in at `when`, panned for the place x (seen at simulated time frame_time)."""
        if sound is None or not len(sound):
            return
        left, right = self.camera.gains(frame_time * self.sim_fps - 1.0, x)
        s = int(when * SR)
        n = min(len(sound), len(self.buf) - s)
        if n <= 0 or s < 0:
            return
        self.buf[s:s + n, 0] += gain * left * sound[:n]
        self.buf[s:s + n, 1] += gain * right * sound[:n]


# -------------------------------------------------------------------------------------------- score
class Score:
    """Renders the events of a simulation for an edit."""

    def __init__(self, events, cfg, library=None, seed=0, kinds=None):
        """kinds: render only these kinds of LEVELS (stems, diagnostics); default all."""
        self.ev, self.cfg = events, cfg
        self.kinds = set(kinds or LEVELS)
        self.lib = library if library is not None else Library()
        self.rng = np.random.default_rng(seed)
        gains = cfg["audio"]["gains"]
        unknown = set(gains) - set(LEVELS)
        if unknown:
            raise KeyError(f"unknown audio.gains {sorted(unknown)}; kinds: {sorted(LEVELS)}")
        self.level = {k: db(v + gains.get(k, 0.0)) for k, v in LEVELS.items()}
        self.bubbles = self._bubble_energies()

    def rows(self, kind):
        table = self.ev[kind]
        cols = table["columns"]
        return [dict(zip(cols, r)) for r in table["rows"]]

    def recording(self, key, pitch):
        hit = self.lib.hit(key, self.rng)
        return None if hit is None else varispeed(hit, SR / pitch)

    def creak(self, pitch):
        """The loudest 0.4 s of the rope recording (a rope creaking as it gives), or None."""
        bed = self.lib.bed("creak")
        if bed is None:
            return None
        mono = bed.mean(1)
        n = int(0.4 * SR)
        if len(mono) <= n:
            return None
        energy = np.convolve(mono ** 2, np.ones(n), mode="valid")
        start = int(np.argmax(energy))
        seg = mono[start:start + n].copy()
        fade = int(0.02 * SR)
        seg[:fade] *= np.linspace(0.0, 1.0, fade)
        seg[-fade:] *= np.linspace(1.0, 0.0, fade)
        return varispeed(synth.peak1(seg), SR / pitch)

    def shot(self, track):
        """Every kind of event this shot shows, into its track."""
        for kind, render in (("impacts", self._impacts), ("pour", self._pour), ("bubbles", self._bubbles),
                             ("drops", self._drops), ("hits", self._hits), ("whoosh", self._whoosh)):
            if kind in self.kinds:
                render(track)
        self._moments(track)

    def _impacts(self, track):
        big = {}  # surface -> time of the last splash given a recording
        for e in self.rows("impacts"):
            spot = track.place(e["t"])
            if spot is None or e["power"] < MIN_IMPACT:
                continue
            when, pitch = spot
            x = (e["x"], e["y"], e["z"])
            key = {"water": "plunge", "deck": "cascade"}.get(e["surface"])
            new_splash = e["t"] - big.get(e["surface"], -1.0) > 0.4
            if e["power"] > BIG_SPLASH and key and new_splash:
                rec = self.recording(key, pitch)
                if rec is not None:  # the recording stands for the splash's first ~0.1 s
                    big[e["surface"]] = e["t"]
                    track.add(rec, when, x, e["t"], self.level["impacts"] * amp(0.1 * e["power"]))
                    continue
            gain = self.level["impacts"] * amp(e["energy"]) * (1.0 if new_splash else 0.5)
            track.add(synth.splash(SR / pitch, e["speed"], e["mass"], e["surface"], self.rng), when, x, e["t"], gain)

    def _bubbles(self, track):
        for e, energy in self.bubbles:
            spot = track.place(e["t"])
            if spot is not None:
                when, pitch = spot
                track.add(synth.bubble(SR / pitch, e["radius"], self.rng), when, (e["x"], e["y"], e["z"]), e["t"],
                          self.level["bubbles"] * amp(energy))

    def _drops(self, track):
        for e in self.rows("drops"):
            spot = track.place(e["t"])
            if spot is None or e["speed"] < 0.3:  # spray rejoining water at walking pace makes no sound
                continue
            when, pitch = spot
            energy = e["weight"] * 0.5 * DROP_MASS * e["speed"] ** 2
            track.add(synth.drop(SR / pitch, e["speed"], bool(e["solid"]), self.rng), when,
                      (e["x"], e["y"], e["z"]), e["t"], self.level["drops"] * amp(energy))

    def _hits(self, track):
        for e in self.ev["hits"]:
            spot = track.place(e["t"])
            if spot is None:
                continue
            when, pitch = spot
            fs = SR / pitch
            if e["surface"] == "water":
                sound = self.recording("plop", pitch)
                if sound is None:
                    sound = synth.mix_into(synth.splash(fs, e["dv"], e["mass"], "water", self.rng),
                                           0.8 * synth.bubble(fs, 0.008, self.rng, rise=0.3))
            elif e["surface"] == "deck":
                sound = synth.knock(fs, e["material"], self.rng)
            else:
                sound = synth.splash(fs, e["dv"], 0.0, "cloth", self.rng)
            gain = self.level["hits"] * amp(0.5 * e["mass"] * e["dv"] ** 2) * (db(KNOCK) if e["surface"] == "deck" else 1.0)
            track.add(sound, when, e["x"], e["t"], gain)

    def _moments(self, track):
        """The pop, the snap-back, a corner slipping (the rope recording's creak) and its ring hitting the
        deck."""
        for events, kind, key, make in (("tears", "pop", "pop", synth.pop), ("snaps", "snap", "snap", synth.snap),
                                        ("slips", "slip", None, synth.slip), ("clinks", "clink", "ring", None)):
            if kind not in self.kinds:
                continue
            for e in self.ev[events]:
                spot = track.place(e["t"])
                if spot is None:
                    continue
                when, pitch = spot
                sound = self.recording(key, pitch) if key else self.creak(pitch) if kind == "slip" else None
                if sound is None:
                    sound = make(SR / pitch, self.rng) if make else synth.knock(SR / pitch, "metal", self.rng)
                track.add(sound, when, e["x"], e["t"], self.level[kind])

    def _bubble_energies(self):
        """Every bubble sample with its share of the energy of the splashes since the frame before: by a^2
        among the samples of its frame. The pour's own bubbles are its sound already (recorded, or the
        bubble cloud of synth.stream), so only the other impacts count."""
        times = np.asarray(self.ev.get("times") or [], float)
        water = [(e["t"], e["energy"]) for e in self.rows("impacts")]
        wt = np.array([w[0] for w in water]) if water else np.zeros(0)
        we = np.array([w[1] for w in water]) if water else np.zeros(0)
        by_frame = {}
        for e in self.rows("bubbles"):
            by_frame.setdefault(e["t"], []).append(e)
        out = []
        for t, group in by_frame.items():
            k = int(np.searchsorted(times, t))
            before = times[k - 1] if k > 0 else -np.inf
            budget = we[(wt > before) & (wt <= t)].sum()
            area = np.array([e["radius"] ** 2 for e in group])
            out += [(e, budget * a / area.sum()) for e, a in zip(group, area)]
        return out
    def _pour(self, track):
        """The stream landing: one continuous sound following the power of the young water's impacts."""
        rows = [e for e in self.rows("pour") if track.place(e["t"]) is not None]
        if not rows:
            return
        frame = 1.0 / track.fps
        n = int(np.ceil(track.duration / frame)) + 1
        power, count, pitch = np.zeros(n), np.zeros(n), np.ones(n)
        where = np.zeros((n, 3))
        for e in rows:
            when, p = track.place(e["t"])
            k = int(when / frame)
            power[k] += e["power"]
            count[k] += 1
            pitch[k] = p
            where[k] = (e["x"], e["y"], e["z"])
        seen = np.flatnonzero(count)
        if not power.any():
            return
        # the mean power over the rows of a video frame (exports may be denser than the shot), bridged
        # across short runs of video frames without a row, so the same pour sounds the same in every
        # shot; a longer silence is a pause in the pour
        window = max(3, int(round(0.25 / frame)))
        level = np.interp(np.arange(n), seen, power[seen] / count[seen], left=0.0, right=0.0)
        for a, b in zip(seen[:-1], seen[1:]):
            if b - a > window:
                level[a + 1:b] = 0.0
        p = float(np.median(pitch[seen]))
        steady = np.maximum(ndimage.uniform_filter1d(level, window), 0.0)  # a pour sounds steady
        env = np.interp(np.arange(int(n * frame * SR)) / SR, (np.arange(n) + 0.5) * frame,
                        [amp(P * POUR_TIME) for P in steady])
        bed = self.lib.bed("pour")
        if bed is not None:
            sound = np.resize(varispeed(bed.mean(1), SR / p), len(env))
        else:  # bubbles at a rate that follows the power
            rates = steady / max(steady.max(), 1e-9) * 400.0
            sound = synth.stream(SR / p, rates, frame * p, self.rng)[:len(env)]
        sound = synth.unit_rms(sound) * env[:len(sound)]  # a continuous sound: its level is its RMS
        centre = (where[seen] * power[seen, None]).sum(0) / power[seen].sum()
        t_mid = float(np.mean([e["t"] for e in rows]))
        track.add(sound, 0.0, centre, t_mid, self.level["pour"])

    def _whoosh(self, track):
        for name, fl in self.ev["flights"].items():
            if fl.get("material") not in ("dart", "metal"):
                continue
            t = np.asarray(fl["t"])
            speed = np.asarray(fl["speed"])
            fast = speed > WHOOSH_SPEED
            if not fast.any():
                continue
            frame = 1.0 / track.fps
            n = int(np.ceil(track.duration / frame)) + 1
            v = np.zeros(n)
            pitches, places, times = [], [], []
            for ti, si, xi in zip(t[fast], speed[fast], np.asarray(fl["x"])[fast]):
                spot = track.place(ti)
                if spot is None:
                    continue
                k = int(spot[0] / frame)
                v[k] = max(v[k], si)
                pitches.append(spot[1])
                places.append(xi)
                times.append(ti)
            if not v.any():
                continue
            p = float(np.median(pitches))
            sound = synth.whoosh(SR / p, v, frame * p, self.rng)  # one value per video frame of the shot
            mid = len(places) // 2  # where and when the shot shows the middle of the flight
            track.add(sound, 0.0, places[mid], float(times[mid]), self.level["whoosh"])

    def garden(self, edit):
        """The ambience for the whole clip at GARDEN_LUFS, quieter and darker where the picture is slowed
        down (None if switched off)."""
        if not self.cfg["audio"]["ambience"] or "garden" not in self.kinds:
            return None
        n = int(edit.length * SR)
        bed = self.lib.bed("garden")
        if bed is not None:
            air = np.resize(bed, (n, 2)) if len(bed) < n else bed[:n]
        else:
            air = np.stack([synth.garden(SR, n, self.rng), synth.garden(SR, n, self.rng)], 1)
        level = loudness(air)
        if np.isfinite(level):
            air = air * db(GARDEN_LUFS - level)
        dark = signal.sosfilt(signal.butter(2, 1500.0, fs=SR, output="sos"), air, axis=0)
        slow = np.zeros(n)
        for s in edit.shots:
            frames = np.asarray(s["frames"], float)
            step = np.median(np.diff(frames)) if len(frames) > 1 else 1.0
            slowdown = edit.sim_fps / (edit.fps * step)
            a, b = int(s["start"] * SR), int((s["start"] + s["duration"]) * SR)
            slow[a:b] = 1.0 if slowdown > SLOW else 0.0
        slow = ndimage.uniform_filter1d(slow, int(0.4 * SR))[:, None]  # 0.4 s ramps at the shot changes
        return ((air * (1.0 - slow) + 0.4 * dark * slow) * self.level["garden"]).astype(np.float32)


def soundtrack(edit, events, cfg, cameras, library=None, kinds=None):
    """The clip's events and its garden, each (n, 2) float32 at SR (the garden None if off), before
    mastering. cameras: shot name -> Camera; kinds: only these kinds of sound (default all)."""
    score = Score(events, cfg, library, kinds=kinds)
    out = np.zeros((int((edit.length + TAIL) * SR), 2), np.float32)
    for k, shot in enumerate(edit.shots):
        track = ShotTrack(shot, edit, cameras[shot["name"]], cfg["audio"]["pitch"])
        score.shot(track)
        buf = track.buf
        n_shot = int(shot["duration"] * SR)
        fade_in = int(shot["fade"] * SR)
        nxt = edit.shots[k + 1]["fade"] if k + 1 < len(edit.shots) else 0.0
        env = np.ones(len(buf))
        if fade_in:
            env[:fade_in] = np.linspace(0.0, 1.0, fade_in)
        out_len = int(nxt * SR) if nxt else int(TAIL * SR)  # crossfade out, or ring on past the cut
        end = n_shot - (int(nxt * SR) if nxt else 0)
        env[end:end + out_len] = np.linspace(1.0, 0.0, max(out_len, 1))[:len(env[end:end + out_len])]
        env[end + out_len:] = 0.0
        s = int(shot["start"] * SR)
        n = min(len(buf), len(out) - s)
        out[s:s + n] += buf[:n] * env[:n, None]
    end, fade = int(edit.length * SR), int(0.3 * SR)  # the clip ends: fade out with its last frame
    out = out[:end]
    garden = score.garden(edit)
    for x in (out, garden):
        if x is not None:
            x[end - fade:end] *= np.linspace(1.0, 0.0, fade)[:, None]
    return out, garden


def score_clip(edit_path, video=None, look=(), assignments=(), log=print):
    """Score a clip from its edit (and mux the sound into `video`, default the edit's clip)."""
    from acgsim.export import load_meta
    from render.blender.acgblend.settings import resolve
    from render.edit import Edit

    edit = Edit.read(edit_path)
    sim = Path(edit.sim)
    meta = load_meta(sim)
    cfg = resolve(meta.get("render", {}), look, assignments)
    events = json.loads((sim / "audio" / "events.json").read_text())
    cameras = {}
    for shot in edit.shots:
        path_file = sim / "camera" / f"{shot['name']}.json"
        cameras[shot["name"]] = Camera(json.loads(path_file.read_text())) if path_file.exists() else Camera(cfg=cfg)
    lib = Library()
    log(f"[audio] recordings: {lib.used() or 'none (all synthesised)'}")
    mix = master(*soundtrack(edit, events, cfg, cameras, lib))
    clip = Path(str(edit_path).removesuffix(".edit.json"))
    wav = clip.with_suffix(".wav")
    from scipy.io import wavfile

    wavfile.write(wav, SR, mix)
    log(f"[audio] {wav}: {len(mix) / SR:.1f} s, {loudness(mix):.1f} LUFS, peak {20 * np.log10(np.abs(mix).max()):.1f} dBFS")
    video = Path(video) if video else clip.with_suffix(".mp4")
    if video.exists():
        mux(video, wav)
    return wav


def mux(video, wav):
    """Put the sound into the MP4 (the picture is copied as it is)."""
    import imageio_ffmpeg

    tmp = video.with_suffix(".sound.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
                    "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(video)
    print(f"[audio] muxed into {video}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("edit", help="<clip>.edit.json written by scripts/make_video.py")
    ap.add_argument("--video", default=None, help="MP4 to put the sound into (default: the clip)")
    ap.add_argument("--look", nargs="*", default=[], help="look files, as for the renderer (audio settings)")
    ap.add_argument("--set", nargs="*", default=[], help="single settings, e.g. audio.pitch=0.4")
    args = ap.parse_args()
    score_clip(args.edit, args.video, args.look, args.set)


if __name__ == "__main__":
    main()
