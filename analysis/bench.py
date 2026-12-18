"""Reproduces every number in the README. Writes analysis/results.json.
  python analysis/bench.py            # classification, loop detection, loudness agreement, speed, CC0 check
Optional: pip install pyloudnorm (compared if present); ffmpeg on PATH (compared if present); network for CC0 files."""
import collections
import importlib.metadata as md
import json
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
from scipy import signal

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import fetch_cc0  # noqa: E402
import synth  # noqa: E402
from sfx_forensics import core  # noqa: E402

TEST_SEEDS = [101, 102, 103, 104, 105]  # the model was fitted on seed 1, thresholds were set on seeds 1-3
PER_CLASS = 40
KIND_TO_LABEL = {"pure_tone": "tone", "synthetic": "synth", "recorded": "recorded"}


def classification():
    cm = {a: {b: 0 for b in synth.CLASSES} for a in synth.CLASSES}
    fam = collections.defaultdict(lambda: [0, 0])
    items, flags_on_clean = [], 0
    for seed in TEST_SEEDS:
        for d in synth.make_set(seed, PER_CLASS):
            r = core.analyze_array(d["x"], d["sr"], d["name"])
            got = KIND_TO_LABEL[r["kind"]]
            cm[d["label"]][got] += 1
            f = fam[(d["label"], d["family"].replace("+floor", " +floor").replace("+quiet", " +quiet"))]
            f[0] += got == d["label"]
            f[1] += 1
            flags_on_clean += "looped" in r["flags"]
            items.append((d, r))
    n = sum(sum(v.values()) for v in cm.values())
    ok = sum(cm[c][c] for c in synth.CLASSES)
    per = {c: {"recall": cm[c][c] / max(sum(cm[c].values()), 1),
               "precision": cm[c][c] / max(sum(cm[a][c] for a in synth.CLASSES), 1)} for c in synth.CLASSES}
    hard = {k: v for k, v in fam.items() if "+floor" in k[1] or "+quiet" in k[1]}
    plain = {k: v for k, v in fam.items() if k not in hard}
    acc = lambda g: sum(v[0] for v in g.values()) / sum(v[1] for v in g.values())  # noqa: E731
    return {"seeds": TEST_SEEDS, "files": n, "accuracy": ok / n, "confusion": cm, "per_class": per,
            "accuracy_plain_cases": acc(plain), "accuracy_hard_cases": acc(hard),
            "by_family": {f"{k[0]}/{k[1]}": {"correct": v[0], "n": v[1]} for k, v in sorted(fam.items())},
            "looped_false_positives": int(flags_on_clean)}, items


def loop_detection(rng_seed=7, n_files=60):
    """Tile a short sound 2-4 times (a loop) and check the 'looped' flag; also check the same sounds un-tiled."""
    rng = np.random.default_rng(rng_seed)
    hit = miss_single = 0
    for i in range(n_files):
        maker = (synth._noise_burst, synth._impact, synth._scrape, synth._ambience)[i % 4]
        x, _ = maker(rng)
        x = x[: int(rng.uniform(0.4, 1.2) * synth.SR)]
        x = synth._fade(x / np.max(np.abs(x)) * 0.5, 5)
        looped = np.tile(x, rng.integers(2, 5))
        hit += "looped" in core.analyze_array(looped, synth.SR)["flags"]
        miss_single += "looped" in core.analyze_array(np.concatenate([x, np.zeros(synth.SR // 2)]), synth.SR)["flags"]
    return {"files": n_files, "detected": hit, "false_alarms_on_single_copies": miss_single}


def _ffmpeg_lufs(path):
    """Final integrated loudness from ffmpeg's ebur128 filter (metadata gives 3 decimals; the summary only 1)."""
    r = subprocess.run([shutil.which("ffmpeg"), "-nostdin", "-hide_banner", "-nostats", "-i", str(path), "-af",
                        "ebur128=metadata=1,ametadata=mode=print:key=lavfi.r128.I:file=-", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace").stdout
    return float(re.findall(r"lavfi\.r128\.I=(-?[\d.]+)", r)[-1])


def loudness(items, cc0_dir):
    """Compare integrated LUFS with ffmpeg ebur128 and pyloudnorm on WAV files (16-bit, mono 44.1k, stereo 48k, CC0 files)."""
    try:
        import pyloudnorm as pyln
    except ImportError:
        pyln = None
    have_ff = shutil.which("ffmpeg") is not None
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        paths = []
        for i, (d, _) in enumerate(items):
            if i % 5 or len(d["x"]) < d["sr"]:  # every 5th file, at least 1 s
                continue
            x = d["x"]
            if i % 10 == 0:  # half of them: resample to 48 kHz stereo with a different level per channel
                x = signal.resample_poly(x, 160, 147)
                x = np.stack([x, x * 0.6], axis=1)
                sr, tag = 48000, "stereo48k"
            else:
                sr, tag = d["sr"], "mono44k"
            p = tmp / f"{d['name']}.wav"
            sf.write(p, x, sr, subtype="PCM_16")
            paths.append((p, tag))
        for p in sorted(pathlib.Path(cc0_dir).glob("*")) if pathlib.Path(cc0_dir).exists() else []:
            paths.append((p, "cc0"))
        for p, tag in paths:
            x, sr = core.load(p)
            if len(x) < sr:
                continue
            mine = core.loudness_lufs(x, sr)
            if not np.isfinite(mine) or mine < -60:
                continue
            row = {"tag": tag, "file": p.name, "mine": mine}
            if have_ff:
                row["ffmpeg"] = _ffmpeg_lufs(p)
            if pyln is not None:
                y = x if x.shape[1] > 1 else x[:, 0]
                row["pyloudnorm"] = float(pyln.Meter(sr).integrated_loudness(y))  # its default filter constants are rounded
                row["pyloudnorm_deman"] = float(pyln.Meter(sr, filter_class="DeMan").integrated_loudness(y))  # exact BS.1770 constants
            rows.append(row)
    out = {"files": len(rows), "pyloudnorm_version": md.version("pyloudnorm") if pyln else None,
           "ffmpeg": have_ff, "rows": rows}
    for ref in ("ffmpeg", "pyloudnorm", "pyloudnorm_deman"):
        d = np.array([r["mine"] - r[ref] for r in rows if ref in r])
        if len(d):
            out[ref] = {"n": len(d), "mean_abs_diff_lu": float(np.abs(d).mean()), "max_abs_diff_lu": float(np.abs(d).max()),
                        "within_0.1_lu": float(np.mean(np.abs(d) <= 0.1)), "within_0.05_lu": float(np.mean(np.abs(d) <= 0.05))}
    return out


def speed(items):
    """Analysis time per file (in memory) and from a WAV on disk, for the generated set."""
    t_mem, t_disk, dur = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (d, _) in enumerate(items):
            core.analyze_array(d["x"], d["sr"])  # warm-up for the first, harmless for the rest
            t = time.perf_counter()
            core.analyze_array(d["x"], d["sr"])
            t_mem.append(time.perf_counter() - t)
            dur.append(len(d["x"]) / d["sr"])
            if i % 6 == 0:
                p = pathlib.Path(tmp) / "x.wav"
                sf.write(p, d["x"], d["sr"], subtype="PCM_16")
                t = time.perf_counter()
                core.analyze(p)
                t_disk.append(time.perf_counter() - t)
    t_mem = np.array(t_mem) * 1000
    dur = np.array(dur)
    return {"files": len(items), "median_ms": float(np.median(t_mem)), "p95_ms": float(np.percentile(t_mem, 95)),
            "mean_duration_s": float(dur.mean()), "ms_per_audio_second": float(np.median(t_mem / dur)),
            "from_disk_median_ms": float(np.median(np.array(t_disk) * 1000)),
            "durations_s": [round(float(v), 2) for v in dur], "times_ms": [round(float(v), 2) for v in t_mem]}


def cc0_check(cc0_dir):
    srcs = fetch_cc0.fetch(cc0_dir)
    rows = []
    for s in srcs:
        r = core.analyze(pathlib.Path(cc0_dir) / s["file"])
        rows.append({"file": s["file"], "page": s["page"], "license": s["license"], "label": s["label"], "kind": r["kind"],
                     "synthetic_probability": r["synthetic_probability"], "duration_s": r["duration_s"],
                     "lufs": r["lufs"], "peak_dbfs": r["peak_dbfs"], "flags": r["flags"]})
    return {"files": len(rows), "called_recorded": sum(r["kind"] == "recorded" for r in rows), "rows": rows}


def main():
    cc0_dir = HERE.parent / ".cache" / "cc0"
    cls, items = classification()
    res = {"machine": {"cpu": platform.processor(), "os": platform.platform(), "python": platform.python_version(),
                       "numpy": np.__version__, "scipy": md.version("scipy"), "soundfile": md.version("soundfile")},
           "classification": cls, "loop_detection": loop_detection(), "loudness": loudness(items, cc0_dir),
           "speed": speed(items), "cc0": cc0_check(cc0_dir)}
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    c, s = res["classification"], res["speed"]
    print(f"accuracy {c['accuracy']:.3f} on {c['files']} files; loops {res['loop_detection']}; median {s['median_ms']:.1f} ms/file")
    for k in ("ffmpeg", "pyloudnorm", "pyloudnorm_deman"):
        print(k, res["loudness"].get(k))


if __name__ == "__main__":
    main()
