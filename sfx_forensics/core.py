"""Measure one sound-effect file: loudness, peak, onset, spectrum, noise floor, clipping, loop and tone flags,
and a real-recording vs synthesised verdict. Only numpy, scipy and soundfile are needed."""
import json
import math
import pathlib
import shutil
import subprocess

import numpy as np
import soundfile as sf
from scipy import signal

# Logistic model for "synthetic" vs "recorded", fitted by analysis/fit_model.py on its own seed
# (the accuracy in the README is measured on other seeds). Weights live in model.json, order = FEATURES.
FEATURES = ("silent_frac", "floor_db", "attack_flat", "centroid_cv", "env_rough", "line_frac")
MODEL = json.loads((pathlib.Path(__file__).parent / "model.json").read_text()) \
    if (pathlib.Path(__file__).parent / "model.json").exists() else \
    {"bias": 0.0, "mean": [0.0] * 6, "scale": [1.0] * 6, "w": [0.0] * 6}


# ------------------------------------------------------------------ io
def load(path):
    """Return (samples [n, channels] float64, sample rate). Falls back to ffmpeg for formats libsndfile lacks."""
    try:
        x, sr = sf.read(str(path), always_2d=True, dtype="float64")
        return x, sr
    except Exception as err:  # noqa: BLE001 - any decoder failure -> try ffmpeg
        ff = shutil.which("ffmpeg")
        if not ff:
            raise RuntimeError(f"cannot decode {path}: {err}") from err
        sr = 48000
        try:
            raw = subprocess.run([ff, "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                                 capture_output=True, check=True).stdout
        except subprocess.CalledProcessError as e2:
            raise RuntimeError(f"cannot decode {path}: {e2.stderr.decode(errors='replace').strip() or err}") from err
        return np.frombuffer(raw, np.float32).astype(np.float64)[:, None], sr


# ------------------------------------------------------------------ loudness (ITU-R BS.1770-4)
def _k_weight_sos(fs):
    """K-weighting (BS.1770): high shelf + 38 Hz high-pass, coefficients derived for any sample rate."""
    G, Q, fc = 3.999843853973347, 0.7071752369554196, 1681.9744509555319
    Vh = 10 ** (G / 20)
    Vb = Vh ** 0.4996667741545416
    K = math.tan(math.pi * fc / fs)
    d = 1 + K / Q + K * K
    shelf = [(Vh + Vb * K / Q + K * K) / d, 2 * (K * K - Vh) / d, (Vh - Vb * K / Q + K * K) / d, 1, 2 * (K * K - 1) / d, (1 - K / Q + K * K) / d]
    Q2, fc2 = 0.5003270373238773, 38.13547087613982
    K = math.tan(math.pi * fc2 / fs)
    d = 1 + K / Q2 + K * K
    return np.array([shelf, [1, -2, 1, 1, 2 * (K * K - 1) / d, (1 - K / Q2 + K * K) / d]])


def loudness_lufs(x, sr):
    """Integrated loudness in LUFS (400 ms blocks, 75 % overlap, -70 LUFS and -10 LU gates).
    Clips shorter than one block are measured as a single block. x: [n, channels]."""
    x = x[:, :2] if x.shape[1] > 2 else x  # shortcut: surround channel weights are not applied
    y = signal.sosfilt(_k_weight_sos(sr), x, axis=0)
    blk, step = int(0.4 * sr), int(0.1 * sr)
    if len(y) <= blk:
        z = np.mean(y ** 2, axis=0, keepdims=True)
    else:
        starts = np.arange(0, len(y) - blk + 1, step)
        c = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y ** 2, axis=0)])
        z = (c[starts + blk] - c[starts]) / blk
    zt = z.sum(axis=1)  # all channels have weight 1.0
    l = -0.691 + 10 * np.log10(zt + 1e-20)
    keep = l > -70
    if not keep.any():
        return -math.inf
    rel = -0.691 + 10 * math.log10(zt[keep].mean()) - 10
    keep &= l > rel
    return -0.691 + 10 * math.log10(zt[keep].mean()) if keep.any() else -math.inf


def _db(v):
    return 20 * math.log10(v) if v > 0 else -math.inf


# ------------------------------------------------------------------ features
def _frame_db(m, sr):
    hop = max(sr // 100, 1)
    w = 2 * hop
    if len(m) < w:
        m = np.pad(m, (0, w - len(m)))
    fr = np.lib.stride_tricks.sliding_window_view(m, w)[::hop]
    return 10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12), hop


def _flatness(p):
    p = p + 1e-20
    return float(np.exp(np.mean(np.log(p))) / np.mean(p))


def _loop_lag(m, sr):
    """Best repeat lag (s) and its normalised correlation, for lags between 0.25 s and half the clip."""
    n = len(m)
    lo, hi = int(0.25 * sr), n // 2
    if hi <= lo:
        return 0.0, 0.0
    nf = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(m, nf)
    ac = np.fft.irfft(F * np.conj(F), nf)[: hi + 1]
    c = np.concatenate([[0], np.cumsum(m ** 2)])
    lags = np.arange(lo, hi + 1)
    head, tail = c[n - lags], c[n] - c[lags]  # energy of m[:n-lag] and m[lag:]
    r = ac[lags] / np.sqrt(head * tail + 1e-20)
    k = int(np.argmax(r))
    return lags[k] / sr, float(r[k])


def measure(x, sr):
    """x: [n, channels] float64. Returns the measurement dict (no verdict yet)."""
    m = x.mean(axis=1)
    n = len(m)
    peak = float(np.max(np.abs(x))) if n else 0.0
    tp = float(np.max(np.abs(signal.resample_poly(x, 4, 1, axis=0)))) if n else 0.0
    db, hop = _frame_db(m, sr)
    floor, top = float(np.percentile(db, 10)), float(db.max())
    thr = max(floor + 15, top - 40)
    onset = 0.0 if top - floor < 15 else float(np.argmax(db > thr) * hop / sr)

    nf = 1 << max(10, (n - 1).bit_length())
    P = np.abs(np.fft.rfft(m * np.hanning(n), nf)) ** 2
    P /= P.sum() + 1e-30
    freqs = np.fft.rfftfreq(nf, 1 / sr)
    cum = np.cumsum(P)
    k = int(P.argmax())
    peak_hz = float(freqs[k])
    wd = int(np.ceil(2.5 * nf / max(n, 1)))  # Hann main lobe is +-2 bins of the unpadded FFT
    tonal = float(P[max(k - wd, 0): k + wd + 1].sum())
    line = float(np.sort(P)[::-1][: max(1, len(P) // 500)].sum())

    # frame spectra of the active part (within 30 dB of the loudest frame)
    f, _, S = signal.stft(m, sr, nperseg=min(2048, max(n, 256)), noverlap=min(1024, max(n, 256) // 2))
    S = np.abs(S) ** 2 + 1e-20
    e = S.sum(axis=0)
    act = e > e.max() * 1e-3
    Sa = S[:, act]
    cent = (f[:, None] * Sa).sum(axis=0) / Sa.sum(axis=0)
    # attack: flatness of 40 ms starting 5 ms before the onset
    a0 = max(int((onset - 0.005) * sr), 0)
    seg = m[a0: a0 + int(0.04 * sr)]
    attack = _flatness(np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2) if len(seg) > 64 else 0.0
    actf = db > top - 30
    d2 = np.diff(np.diff(db[actf])) if actf.sum() > 4 else np.zeros(2)

    clip = np.abs(x) >= 0.999
    runs = int(np.sum(np.diff(np.concatenate([[0], clip.any(axis=1).astype(int)])) == 1)) if n else 0
    lag, r = _loop_lag(m, sr)
    return {
        "duration_s": n / sr, "sample_rate": sr, "channels": x.shape[1],
        "peak_dbfs": _db(peak), "true_peak_dbtp": _db(tp), "lufs": loudness_lufs(x, sr),
        "onset_s": onset, "noise_floor_dbfs": floor, "loudest_frame_dbfs": top,
        "centroid_hz": float((f * S.sum(axis=1)).sum() / S.sum()),
        "rolloff95_hz": float(freqs[min(int(np.searchsorted(cum, 0.95)), len(freqs) - 1)]),
        "flatness": _flatness(P[1:] + 1e-30),
        "dominant_hz": peak_hz, "tonal_concentration": tonal,
        "clipped_samples": int(clip.sum()), "clip_runs": runs,
        "dc_offset": float(m.mean()) if n else 0.0,
        "loop_lag_s": lag, "loop_corr": r,
        "features": {
            "silent_frac": float(np.mean(db < -100)), "floor_db": max(floor, -120.0),
            "attack_flat": math.log10(attack + 1e-9),
            "centroid_cv": float(cent.std() / (cent.mean() + 1e-9)),
            "env_rough": float(np.std(d2)), "line_frac": line,
        },
    }


# ------------------------------------------------------------------ verdict
def synth_probability(feats, model=None):
    model = model or MODEL
    z = np.array([feats[k] for k in FEATURES])
    z = (z - np.array(model["mean"])) / np.array(model["scale"])
    return float(1 / (1 + math.exp(-(model["bias"] + float(z @ np.array(model["w"]))))))


def verdict(m, model=None):
    """Return (kind, synth_probability, flags). kind: pure_tone | synthetic | recorded."""
    p = synth_probability(m["features"], model)
    tone = m["tonal_concentration"] >= 0.97
    kind = "pure_tone" if tone else ("synthetic" if p >= 0.5 else "recorded")
    flags = []
    if tone:
        flags.append("pure tone")
    if m["clip_runs"] >= 1 and m["clipped_samples"] >= 3:
        flags.append("clipped")
    if m["loop_corr"] >= 0.97 and m["features"]["line_frac"] < 0.85 and not tone:
        flags.append("looped")
    if m["features"]["silent_frac"] > 0.02 or m["noise_floor_dbfs"] < -100:
        flags.append("digital silence")
    if m["noise_floor_dbfs"] > -45 and m["loudest_frame_dbfs"] - m["noise_floor_dbfs"] >= 12:  # a floor needs gaps to be seen
        flags.append("noisy")
    if m["peak_dbfs"] < -30:
        flags.append("very quiet")
    if m["duration_s"] < 0.05:
        flags.append("very short")
    if abs(m["dc_offset"]) > 0.01:
        flags.append("dc offset")
    return kind, p, flags


def analyze_array(x, sr, name=""):
    """Full report dict for an in-memory signal (mono [n] or [n, channels])."""
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    m = measure(x, sr)
    kind, p, flags = verdict(m)
    return {"file": name, **m, "kind": kind, "synthetic_probability": p, "flags": flags}


def analyze(path):
    x, sr = load(path)
    return analyze_array(x, sr, str(path))
