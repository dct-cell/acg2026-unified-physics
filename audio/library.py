"""CC0 recordings that take the place of generators where a recording sounds better (assets/audio/,
git-ignored; missing ones are synthesised by audio/synth.py, so nothing depends on them).

Download the listed sounds from Freesound (all CC0; downloading needs a free account) into
assets/audio/ and keep the file names: Freesound names a download "<id>__<user>__<title>.<ext>", and
that id is how the file is found (any format ffmpeg reads). A file named "<key>.<ext>" works too.

    python audio/library.py           the list, and which ones are there
"""

import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from audio.synth import SR  # noqa: E402

AUDIO = ROOT / "assets" / "audio"


@dataclass(frozen=True)
class Recording:
    id: int
    user: str
    title: str
    use: str
    kind: str  # "hits": cut into single hits, one picked per event; "bed": a continuous track

    @property
    def url(self) -> str:
        return f"https://freesound.org/people/{urllib.parse.quote(self.user)}/sounds/{self.id}/"


RECORDINGS = {
    "pop": Recording(82121, "Gniffelbaf", "Balloon-Burst-07.wav", "the dart pops the balloon", "hits"),
    "snap": Recording(187354, "baidonovan", "Rubber Band Snap.wav", "the latex snaps back", "hits"),
    "plunge": Recording(442773, "qubodup", "Big Water Splash", "the ball of water lands in the tub", "hits"),
    "cascade": Recording(418417, "wormer2", "Water splash, emptying a bucket 9", "the hammock spills its water",
                         "hits"),
    "plop": Recording(867463, "qubodup", "Waboba Moon Ball Water Splash 8", "a duck drops into the water", "hits"),
    "pour": Recording(521022, "Profispiesser", "FXSaSc Water Pour Small Stream Movement Foley",
                      "the stream from the watering can", "bed"),
    "ring": Recording(767613, "danluxradium", "Ring Drop", "the hammock's ring hits the deck", "hits"),
    "creak": Recording(862995, "Valerie-Vivegnis", "26.07.04- Creaky Playground Swing - Rope Friction 1",
                       "the ropes take the load, the corner slips", "bed"),
    "garden": Recording(459488, "SamuelGremaud", "GARDEN - 1", "the garden under everything", "bed"),
}


def find(key: str):
    """The file of a recording in assets/audio, or None."""
    rec = RECORDINGS[key]
    found = sorted(AUDIO.glob(f"{rec.id}__*")) + sorted(AUDIO.glob(f"{key}.*"))
    return found[0] if found else None


def decode(path, channels: int = 1, sr: int = SR) -> np.ndarray:
    """Any audio file as float32 at sr (through ffmpeg): shape (n,) mono or (n, channels)."""
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", str(channels),
           "-ar", str(sr), "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)
    return x.reshape(-1, channels) if channels > 1 else x


def split_hits(x: np.ndarray, sr: int = SR, floor_db: float = 45.0, weakest_db: float = 20.0) -> list:
    """The single hits in a recording of several (knocks, splashes, drops), each normalised to a peak
    of 1: a hit starts where the envelope rises out of the floor (floor_db below the loudest peak)
    and ends where the next starts or the envelope stays in the floor; hits more than weakest_db
    quieter than the loudest are left out."""
    env = ndimage.maximum_filter1d(np.abs(x), int(0.005 * sr))
    peak = env.max()
    if peak <= 0:
        return []
    loud = env > peak * 10 ** (-floor_db / 20)
    edges = np.flatnonzero(np.diff(loud.astype(np.int8))) + 1
    rises, falls = edges[loud[edges]], edges[~loud[edges]]
    if loud[0]:
        rises = np.r_[0, rises]
    starts = []
    for r in rises:  # a rise after at least 30 ms of quiet starts a new hit, else the hit goes on
        before = falls[falls < r]
        if not starts or (len(before) and r - before[-1] >= int(0.03 * sr)):
            starts.append(int(r))
    hits = []
    for a, b in zip(starts, starts[1:] + [len(x)]):
        a = max(0, a - int(0.003 * sr))
        seg = x[a:b]
        tail = np.flatnonzero(np.abs(seg) > peak * 10 ** (-floor_db / 20))
        if not len(tail):
            continue
        seg = seg[:tail[-1] + 1].astype(np.float64)
        if np.abs(seg).max() < peak * 10 ** (-weakest_db / 20):
            continue
        fade = min(len(seg), int(0.005 * sr))
        seg[-fade:] *= np.linspace(1.0, 0.0, fade)
        hits.append((seg / np.abs(seg).max()).astype(np.float32))
    return hits


def varispeed(x: np.ndarray, fs: float, sr: int = SR) -> np.ndarray:
    """A recording made at sr, rendered at the physical rate fs (see audio/synth.py): played at sr, the
    result is slowed down by fs / sr, lower and longer."""
    if abs(fs - sr) < 1e-6 * sr:
        return x
    ratio = Fraction(fs / sr).limit_denominator(1000)
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=0).astype(np.float32)


class Library:
    """The recordings that are there, decoded once: single hits per key, and the beds."""

    def __init__(self, keys=None):
        self.hits, self.beds = {}, {}
        for key in keys or RECORDINGS:
            path = find(key)
            if path is None:
                continue
            if RECORDINGS[key].kind == "hits":
                hits = split_hits(decode(path))
                if hits:
                    self.hits[key] = hits
            else:
                self.beds[key] = decode(path, channels=2)

    def hit(self, key, rng):
        """One of the hits of a recording, at random (None if it is not there)."""
        hits = self.hits.get(key)
        return hits[rng.integers(len(hits))] if hits else None

    def bed(self, key):
        return self.beds.get(key)

    def used(self):
        return sorted(set(self.hits) | set(self.beds))


def main():
    print(f"Recordings for the soundtrack (CC0, from Freesound) go into {AUDIO.relative_to(ROOT)}/; keep the\n"
          f"downloaded file names. Missing ones are synthesised.\n")
    for key, rec in RECORDINGS.items():
        path = find(key)
        state = f"ok   {path.name}" if path else "MISSING"
        print(f"{key:8s} {state}\n         {rec.title} by {rec.user}: {rec.use}\n         {rec.url}")


if __name__ == "__main__":
    main()
