"""Labelled synthetic test signals (no audio files needed).

Three ground-truth classes, all 44.1 kHz mono, quantised to 16 bit like a real file:
  tone      a single pure sine (test beeps, sine sweeps held at one pitch)
  synth     synthesised sounds: square/saw beeps, FM and additive bells, sfxr-style sweeps,
            noise bursts, smooth-LFO "ambience". A quarter get a noise floor added on purpose,
            so "no noise floor" alone cannot separate them from recordings.
  recorded  SIMULATED recording chain: a physical-ish source (modal impact, stochastic scrape)
            + room reverb + mic noise + band limiting + dithered 16-bit quantisation.
            These are not real recordings; real CC0 files are checked separately (fetch_cc0.py).
"""
import numpy as np
from scipy import signal

SR = 44100
CLASSES = ("tone", "synth", "recorded")


def _t(n):
    return np.arange(n) / SR


def _adsr(n, a, d, s, r):
    e = np.ones(n) * s
    na, nd, nr = int(a * SR), int(d * SR), int(r * SR)
    e[:na] = np.linspace(0, 1, max(na, 1))
    e[na:na + nd] = np.linspace(1, s, max(nd, 1))[:max(0, min(nd, n - na))]
    e[max(n - nr, 0):] *= np.linspace(1, 0, min(nr, n))
    return e


def _fade(x, ms=10):
    k = min(int(ms * SR / 1000), len(x) // 2)
    x[:k] *= np.linspace(0, 1, k)
    x[len(x) - k:] *= np.linspace(1, 0, k)
    return x


def _pink(rng, n):
    w = rng.standard_normal(n)
    f = np.fft.rfft(w)
    f[1:] /= np.sqrt(np.arange(1, len(f)))
    p = np.fft.irfft(f, n)
    return p / np.std(p)


def _lfo(rng, n, hz):
    """Smooth random modulation in 0..1, slow like wind gusts."""
    b, a = signal.butter(2, hz / (SR / 2))
    m = signal.lfilter(b, a, rng.standard_normal(n))
    m = (m - m.min()) / (m.max() - m.min() + 1e-12)
    return m


def _finish(x, rng, peak_db, dither):
    x = x / (np.max(np.abs(x)) + 1e-12) * 10 ** (peak_db / 20)
    q = 1 / 32768
    if dither:
        x = x + (rng.random(len(x)) - rng.random(len(x))) * q  # TPDF dither
    return np.round(np.clip(x, -1, 1) / q) * q


def _pad(x, rng, lead_max=0.3, tail_max=0.4):
    return np.concatenate([np.zeros(int(rng.uniform(0, lead_max) * SR)), x, np.zeros(int(rng.uniform(0.05, tail_max) * SR))])


# ---------------------------------------------------------------- tone
def make_tone(rng):
    dur = rng.uniform(0.4, 3.0)
    f = rng.uniform(120, 9000)
    x = np.sin(2 * np.pi * f * _t(int(dur * SR)) + rng.uniform(0, 6.28))
    x = _fade(x, rng.uniform(2, 30))
    return _finish(_pad(x, rng), rng, rng.uniform(-18, -1), False), "sine"


# ---------------------------------------------------------------- synth
def _square_saw(rng):
    n = int(rng.uniform(0.2, 2.0) * SR)
    f = rng.uniform(100, 2000)
    ph = 2 * np.pi * f * _t(n)
    w = rng.choice(["square", "saw", "triangle"])
    x = {"square": signal.square(ph), "saw": signal.sawtooth(ph), "triangle": signal.sawtooth(ph, 0.5)}[w]
    return x * _adsr(n, 0.005, 0.1, 0.6, 0.15), w


def _fm(rng):
    n = int(rng.uniform(0.4, 2.5) * SR)
    t = _t(n)
    fc, ratio, idx = rng.uniform(150, 1500), rng.choice([1, 1.4, 2, 3.5, 5.07]), rng.uniform(1, 8)
    env = np.exp(-t * rng.uniform(1.5, 8))
    return np.sin(2 * np.pi * fc * t + idx * env * np.sin(2 * np.pi * fc * ratio * t)) * env, "fm"


def _additive_bell(rng):
    n = int(rng.uniform(0.8, 3.0) * SR)
    t = _t(n)
    base = rng.uniform(200, 1200)
    x = sum(np.sin(2 * np.pi * base * r * t) * np.exp(-t * (2 + 2 * k)) / (k + 1)
            for k, r in enumerate([1, 2.0, 2.76, 5.4, 8.93, 11.34]))
    return x, "additive"


def _zap(rng):
    n = int(rng.uniform(0.15, 0.8) * SR)
    t = _t(n)
    f = rng.uniform(300, 3000) * np.exp(-t * rng.uniform(3, 12)) + rng.uniform(40, 200)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = signal.square(ph) if rng.random() < 0.5 else np.sin(ph)
    return x * np.exp(-t * rng.uniform(2, 8)), "sweep"


def _noise_burst(rng):
    n = int(rng.uniform(0.2, 2.0) * SR)
    t = _t(n)
    x = rng.standard_normal(n) if rng.random() < 0.5 else _pink(rng, n)
    if rng.random() < 0.6:
        b, a = signal.butter(2, rng.uniform(800, 9000) / (SR / 2))
        x = signal.lfilter(b, a, x)
    return x * np.exp(-t * rng.uniform(1.5, 9)), "noise_burst"


def _ambience(rng):
    n = int(rng.uniform(1.5, 4.0) * SR)
    x = _pink(rng, n)
    b, a = signal.butter(2, rng.uniform(1500, 8000) / (SR / 2))
    return signal.lfilter(b, a, x) * (0.2 + _lfo(rng, n, rng.uniform(0.3, 1.5))), "ambience"


SYNTH_FAMILIES = (_square_saw, _fm, _additive_bell, _zap, _noise_burst, _ambience)


def make_synth(rng):
    x, fam = SYNTH_FAMILIES[rng.integers(len(SYNTH_FAMILIES))](rng)
    x = _fade(x.copy(), 5)
    x = _pad(x, rng)
    x = x / np.max(np.abs(x))
    if rng.random() < 0.25:  # hard case: synthetic with a mic-like noise floor
        x = x + _pink(rng, len(x)) * 10 ** (rng.uniform(-75, -55) / 20)
        fam += "+floor"
    return _finish(x, rng, rng.uniform(-18, -1), False), fam


# ---------------------------------------------------------------- recorded (simulated chain)
def _impact(rng):
    n = int(rng.uniform(0.6, 2.5) * SR)
    x = np.zeros(n)
    for hit in range(rng.integers(1, 5)):
        at = int((0.05 + hit * rng.uniform(0.15, 0.5)) * SR)
        if at >= n - SR // 10:
            break
        ex = rng.standard_normal(int(rng.uniform(0.002, 0.01) * SR))
        t = _t(n - at)
        body = np.zeros(n - at)
        for _ in range(rng.integers(4, 9)):
            f = rng.uniform(180, 6000)
            body += rng.uniform(0.1, 1) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / rng.uniform(0.02, 0.3))
        sig = np.convolve(body, ex)[: n - at] * rng.uniform(0.4, 1)
        x[at:] += sig
    return x, "impact"


def _scrape(rng):
    # four noise bands, each with its own random slow gain: the spectrum wanders like real friction
    n = int(rng.uniform(1.0, 3.5) * SR)
    out = np.zeros(n)
    for lo in (300, 900, 2200, 5000):
        sos = signal.butter(2, [lo / (SR / 2), min(lo * 2.2, 20000) / (SR / 2)], "band", output="sos")
        out += signal.sosfilt(sos, rng.standard_normal(n)) * _lfo(rng, n, rng.uniform(1, 6)) ** 2
    return out * _adsr(n, 0.05, 0.1, 0.8, 0.3), "scrape"


def _room(rng, x):
    rt = rng.uniform(0.1, 0.6)
    n = int(rt * 1.2 * SR)
    ir = rng.standard_normal(n) * np.exp(-_t(n) * 6.9 / rt)
    for _ in range(rng.integers(3, 8)):  # early reflections
        ir[int(rng.uniform(0.002, 0.04) * SR)] += rng.uniform(0.3, 1.2)
    ir[0] = 3.0
    wet = signal.fftconvolve(x, ir)[: len(x)]
    wet *= np.std(x) / (np.std(wet) + 1e-12)
    mix = rng.uniform(0.1, 0.4)
    return (1 - mix) * x + mix * wet


def make_recorded(rng):
    x, fam = (_impact, _scrape)[rng.integers(2)](rng)
    x = x / (np.max(np.abs(x)) + 1e-12)
    x = _room(rng, x)
    x = _pad(x, rng)
    quiet = rng.random() < 0.25  # hard case: a very quiet studio recording
    floor_db = rng.uniform(-92, -82) if quiet else rng.uniform(-76, -52)
    x = x / np.max(np.abs(x))
    x = x + _pink(rng, len(x)) * 10 ** (floor_db / 20) + 10 ** ((floor_db - 8) / 20) * np.sin(2 * np.pi * 50 * _t(len(x)))
    sos = signal.butter(4, rng.uniform(14000, 20000) / (SR / 2), output="sos")  # mic / codec band limit
    x = signal.sosfilt(sos, x)
    x = signal.sosfilt(signal.butter(2, rng.uniform(30, 90) / (SR / 2), "high", output="sos"), x)
    return _finish(x, rng, rng.uniform(-20, -1), True), fam + ("+quiet" if quiet else "")


MAKERS = {"tone": make_tone, "synth": make_synth, "recorded": make_recorded}


def make_set(seed, per_class=40):
    """Return a list of dicts: name, label, family, x (float64, mono), sr."""
    rng = np.random.default_rng(seed)
    out = []
    for label in CLASSES:
        for i in range(per_class):
            x, fam = MAKERS[label](rng)
            out.append({"name": f"{label}_{seed}_{i:03d}", "label": label, "family": fam, "x": x, "sr": SR})
    return out
