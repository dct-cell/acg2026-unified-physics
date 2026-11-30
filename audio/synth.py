"""Sound generators (NumPy and SciPy): bubbles, drops, splashes, knocks, whooshes, pops, snaps and the
garden.

Every generator renders its sound in physical time at a sample rate `fs`; the mixer plays the samples
at the output rate SR. fs = SR is the sound as it is; fs = SR / pitch plays it slowed down by
1 / pitch, lower and longer (varispeed: at pitch 1/4 a physical second takes 4 SR samples, which play
for 4 s two octaves down; slow-motion shots are scored with pitch = slowdown^-1/2, see mix.py).
Filters and frequencies are in physical Hz, so what would land above the output's Nyquist frequency
is simply left out. All return mono float32 with a peak of 1 (the ambience: unit RMS); the mixer sets
the levels.
"""

import numpy as np
from scipy import signal

SR = 48000

# modes (Hz, decay time s, amplitude) of the things that get hit
WOOD = ((180.0, 0.040, 1.0), (415.0, 0.025, 0.6), (770.0, 0.016, 0.4), (1310.0, 0.010, 0.25))
METAL = ((2150.0, 0.25, 1.0), (2163.0, 0.22, 0.6), (5180.0, 0.15, 0.5), (8900.0, 0.10, 0.3))  # a small ring on
# wood: the contact damps it within a few tenths of a second
RUBBER = ((140.0, 0.045, 1.0), (310.0, 0.020, 0.4))
STEEL_TIP = ((3400.0, 0.030, 1.0), (7900.0, 0.015, 0.5))


def minnaert(radius):
    """Resonance (Hz) of an air bubble of this radius (m) in water near the surface (Minnaert 1933):
    f = sqrt(3 gamma p0 / rho) / (2 pi a), about 3.26 / a."""
    return 3.26 / radius


def ramp_in(n, fs, seconds):
    """Raised-cosine fade-in over `seconds` (avoids clicks), length n."""
    k = max(1, min(n, int(fs * seconds)))
    env = np.ones(n)
    env[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    return env


def band(x, fs, lo, hi, order=2):
    """x band-passed between lo and hi Hz (high-passed if hi reaches the Nyquist frequency); zeros if
    the band lies above it."""
    hi = min(hi, 0.45 * fs)
    if lo >= hi:
        return np.zeros_like(x)
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, x)


def lowpass(x, fs, cutoff, order=2):
    if cutoff >= 0.45 * fs:
        return x
    return signal.sosfilt(signal.butter(order, cutoff, btype="lowpass", fs=fs, output="sos"), x)


def unit_rms(x):
    rms = np.sqrt(np.mean(x * x)) if len(x) else 0.0
    return x / rms if rms > 0 else x


def noise_burst(fs, seconds, lo, hi, rng, decay=None):
    """Band-limited noise, unit RMS before its envelope: fast attack, exponential decay (time
    constant `decay`, default a quarter of the length)."""
    n = max(1, int(fs * seconds))
    t = np.arange(n) / fs
    x = unit_rms(band(rng.standard_normal(n), fs, lo, hi))
    return x * np.exp(-t / (decay or seconds / 4.0)) * ramp_in(n, fs, 0.0008)


def modal(fs, modes, rng, detune=0.04, seconds=None):
    """Struck object: decaying sinusoids, each mode detuned at random by up to `detune` (no two hits
    sound the same)."""
    seconds = seconds or 5.0 * max(m[1] for m in modes)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    out = np.zeros(n)
    for f, tau, a in modes:
        f *= 1.0 + rng.uniform(-detune, detune)
        if f < 0.45 * fs:
            out += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / tau)
    return out * ramp_in(n, fs, 0.0003)


# ---------------------------------------------------------------------------------------- water
def bubble(fs, radius, rng, rise=0.1):
    """An air bubble ringing down after it forms (van den Doel 2005, "Physically based models for
    liquid sounds"): sin(2 pi int f dt) e^(-d t), damping d = 0.043 f0 + 0.0014 f0^1.5 (1/s), with the
    pitch rising as the bubble nears the surface: f = f0 (1 + rise d t)."""
    f0 = minnaert(radius)
    if f0 >= 0.45 * fs:
        return np.zeros(0, np.float32)
    d = 0.043 * f0 + 0.0014 * f0 ** 1.5
    n = int(fs * 7.0 / d)  # -60 dB
    t = np.arange(n) / fs
    phase = 2 * np.pi * f0 * (t + 0.5 * rise * d * t * t) + rng.uniform(0, 2 * np.pi)
    return peak1(np.sin(phase) * np.exp(-d * t) * ramp_in(n, fs, 0.0005))


def drop(fs, speed, on_solid, rng):
    """A drop coming down: on water a tiny splash and the small bubble it traps ("plink"), on a solid
    a short tick, brighter the faster it hits."""
    if on_solid:
        return peak1(noise_burst(fs, 0.006, 1500.0, 4000.0 + 2000.0 * speed, rng))
    plink = bubble(fs, rng.uniform(0.0008, 0.002), rng, rise=0.3)
    splash = noise_burst(fs, 0.010, 1200.0, 3000.0 + 1500.0 * speed, rng) * 0.3
    out = np.zeros(max(len(plink), len(splash)))
    out[:len(plink)] += plink
    out[:len(splash)] += splash
    return peak1(out)


def splash(fs, speed, mass, surface, rng):
    """Water hitting water ("water"), wood ("deck") or cloth ("cloth") at `speed` (m/s), `mass` (kg) of
    it within one frame: a band of noise, brighter and longer for faster water; on wood the boards
    knock, on water a heavy mass adds a low thump (the cavity it opens), cloth muffles everything."""
    length = min(0.04 + 0.012 * speed, 0.16)
    if surface == "cloth":
        out = noise_burst(fs, length, 120.0, 900.0 + 150.0 * speed, rng)
    else:
        bright = 1800.0 + 900.0 * speed
        out = noise_burst(fs, length, 350.0 if surface == "water" else 700.0, bright, rng)
        if surface == "deck":
            knock = modal(fs, WOOD, rng, seconds=0.12) * 0.6
            out = mix_into(out, knock)
        thump_weight = min(1.0, (mass * speed) / 0.05)  # 1 at 50 g m/s (a big splash)
        if surface == "water" and thump_weight > 0.05:
            n = int(fs * 0.16)
            t = np.arange(n) / fs
            f = 95.0 - 45.0 * t / 0.16  # the cavity's note falls as it opens
            thump = np.sin(2 * np.pi * np.cumsum(f) / fs) * np.exp(-t / 0.05) * ramp_in(n, fs, 0.002)
            out = mix_into(out, 1.5 * thump_weight * thump)
    return peak1(out)


def stream(fs, rates, frame_seconds, rng, radii=(0.0008, 0.003)):
    """A pour landing in water: a cloud of small bubbles at the given rates (bubbles per second, one
    value per `frame_seconds` of physical time) over a soft hiss that follows the same envelope."""
    rates = np.maximum(np.asarray(rates, float), 0.0)
    n = int(fs * frame_seconds * len(rates))
    out = np.zeros(n + int(fs * 0.2))
    env = rates[np.minimum((np.arange(n) / (fs * frame_seconds)).astype(np.int64), len(rates) - 1)]
    expected = env.sum() / fs
    count = rng.poisson(expected) if expected > 0 else 0
    if count:
        cdf = np.cumsum(env) / env.sum()
        starts = np.searchsorted(cdf, rng.uniform(0, 1, count))
        for s in starts:
            b = bubble(fs, np.exp(rng.uniform(*np.log(radii))), rng) * rng.uniform(0.3, 1.0)
            out[s:s + len(b)] += b[:len(out) - s]
    level = np.sqrt(env / max(env.max(), 1e-9))
    hiss = unit_rms(band(rng.standard_normal(n), fs, 300.0, 3000.0)) * level * 0.25
    out[:n] += hiss
    return peak1(out)


# ---------------------------------------------------------------------------------------- solids
def knock(fs, material, rng):
    """A body hitting something: "wood" (the deck, the tub), "metal" (a steel ring), "rubber" (a duck),
    "dart" (a steel point on wood)."""
    if material == "metal":
        out = mix_into(modal(fs, METAL, rng, seconds=0.6), 0.2 * noise_burst(fs, 0.003, 2000.0, 9000.0, rng))
    elif material == "rubber":
        out = mix_into(modal(fs, RUBBER, rng, seconds=0.2), 0.15 * noise_burst(fs, 0.012, 150.0, 1200.0, rng))
    elif material == "dart":
        out = mix_into(modal(fs, STEEL_TIP, rng, seconds=0.15), modal(fs, WOOD, rng, seconds=0.2))
    else:
        out = mix_into(modal(fs, WOOD, rng, seconds=0.2), 0.25 * noise_burst(fs, 0.004, 800.0, 5000.0, rng))
    return peak1(out)


def whoosh(fs, speeds, frame_seconds, rng):
    """Air rushing past a fast body, following its speed (one value per `frame_seconds`): noise whose
    level grows as speed^2 and which brightens with speed."""
    v = np.asarray(speeds, float)
    n = int(fs * frame_seconds * len(v))
    if n == 0:
        return np.zeros(0, np.float32)
    t = np.arange(n) / fs
    vt = np.interp(t, (np.arange(len(v)) + 0.5) * frame_seconds, v)
    low = unit_rms(band(rng.standard_normal(n), fs, 250.0, 1200.0))
    high = unit_rms(band(rng.standard_normal(n), fs, 1200.0, 5000.0))
    mixw = np.clip(vt / 12.0, 0.0, 1.0)
    out = ((1.0 - mixw) * low + mixw * high) * (vt / max(v.max(), 1e-9)) ** 2
    return peak1(out * ramp_in(n, fs, 0.01))


def pop(fs, rng):
    """A balloon bursting: the N-wave of the released pressure (a sharp rise, a linear fall through
    zero, ~1.5 ms), a burst of noise from the shredding rubber, and a short low body."""
    n = int(fs * 0.35)
    t = np.arange(n) / fs
    T = 0.0015
    nwave = np.where(t < T, 1.0 - 2.0 * t / T, 0.0)
    shred = noise_burst(fs, 0.03, 300.0, 9000.0, rng, decay=0.006)
    body = np.sin(2 * np.pi * 110.0 * t) * np.exp(-t / 0.04) * 0.4
    out = nwave * ramp_in(n, fs, 0.00005)
    out[:len(shred)] += 0.5 * shred
    return peak1(out + body)


def snap(fs, rng):
    """Rubber snapping back and slapping onto itself: a short bright crack and a low thwack."""
    n = int(fs * 0.12)
    t = np.arange(n) / fs
    crack = noise_burst(fs, 0.008, 700.0, 5000.0, rng)
    thwack = np.sin(2 * np.pi * 170.0 * t) * np.exp(-t / 0.025) * ramp_in(n, fs, 0.0005)
    out = 0.6 * thwack
    out[:len(crack)] += crack
    return peak1(out)


def slip(fs, rng):
    """A rope slipping off a post: rising friction noise and a few creaks."""
    n = int(fs * 0.25)
    t = np.arange(n) / fs
    lo = unit_rms(band(rng.standard_normal(n), fs, 250.0, 700.0))
    hi = unit_rms(band(rng.standard_normal(n), fs, 700.0, 2500.0))
    rise = np.clip(t / 0.2, 0.0, 1.0)
    friction = ((1 - rise) * lo + rise * hi) * np.sin(np.pi * np.clip(t / 0.25, 0, 1)) ** 2
    pulses = np.zeros(n)
    for k in range(4):
        s = int(fs * (0.03 + 0.045 * k + rng.uniform(-0.005, 0.005)))
        if s < n:
            pulses[s] = 1.0
    creak = band(pulses, fs, 450.0, 900.0, order=4) * 40.0
    return peak1(0.6 * friction + creak)


# ---------------------------------------------------------------------------------------- garden
def wind(fs, n, rng):
    """Leaves and air: pink-ish noise below ~900 Hz, swelling in slow gusts."""
    white = rng.standard_normal(n)
    pink = signal.lfilter([0.049922035, -0.095993537, 0.050612699, -0.004408786],
                          [1.0, -2.494956002, 2.017265875, -0.522189400], white)  # 1/f filter (J. O. Smith)
    air = unit_rms(lowpass(pink, fs, 900.0))
    k = max(2, n // int(fs * 1.5) + 2)
    gust = np.interp(np.arange(n), np.linspace(0, n, k), rng.uniform(0.35, 1.0, k))
    return (air * gust).astype(np.float32)


def birds(fs, n, rng, rate=1.2):
    """Sparse birdsong (a stand-in for a recording): short chirps sweeping between 2.5 and 6 kHz with
    a little vibrato, now and then in trills."""
    out = np.zeros(n)
    t0 = 0.0
    while True:
        t0 += rng.exponential(1.0 / rate)
        start = int(t0 * fs)
        if start >= n:
            break
        for k in range(rng.integers(1, 5)):  # a trill of a few chirps
            dur = rng.uniform(0.05, 0.14)
            m = int(dur * fs)
            tt = np.arange(m) / fs
            f = rng.uniform(2500, 4500) + rng.uniform(-1500, 1500) * tt / dur + 150 * np.sin(2 * np.pi * 35 * tt)
            if f.max() >= 0.45 * fs:
                continue
            chirp = np.sin(2 * np.pi * np.cumsum(f) / fs) * np.sin(np.pi * tt / dur) ** 2 * rng.uniform(0.3, 1.0)
            s = start + int(k * (dur + 0.03) * fs)
            out[s:s + m] += chirp[:max(0, min(m, n - s))]
    return out.astype(np.float32)


def garden(fs, n, rng):
    """The ambience when no recording is there: wind in the leaves and a few birds."""
    return (0.7 * wind(fs, n, rng) + 0.25 * birds(fs, n, rng)).astype(np.float32)


def mix_into(a, b):
    """a + b, as long as the longer of the two."""
    out = np.zeros(max(len(a), len(b)))
    out[:len(a)] += a
    out[:len(b)] += b
    return out


def peak1(x):
    """x scaled to a peak of 1, as float32 (silence stays silence)."""
    m = np.abs(x).max() if len(x) else 0.0
    return (x / m if m > 0 else x).astype(np.float32)
