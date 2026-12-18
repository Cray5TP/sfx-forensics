"""Command line: sfx-forensics FILE... [--json] [--report DIR]"""
import argparse
import json
import pathlib
import sys

from . import core


def _fmt(v, nd=1):
    return "-inf" if v == float("-inf") else f"{v:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sfx-forensics", description="Measure sound-effect files and tell recordings from synthesised sounds.")
    ap.add_argument("files", nargs="+", help="audio files (wav, flac, ogg, mp3; anything ffmpeg can decode as a fallback)")
    ap.add_argument("--json", action="store_true", help="print the full measurements as JSON")
    ap.add_argument("--report", metavar="DIR", help="also write an annotated PNG per file into DIR (needs matplotlib)")
    a = ap.parse_args(argv)

    reps = []
    for f in a.files:
        try:
            x, sr = core.load(f)
        except (RuntimeError, OSError) as err:
            print(f"error: {f}: {err}", file=sys.stderr)
            continue
        rep = core.analyze_array(x, sr, f)
        reps.append(rep)
        if a.report:
            try:
                from . import report
            except ImportError:
                sys.exit("--report needs matplotlib: pip install matplotlib")
            out = pathlib.Path(a.report)
            out.mkdir(parents=True, exist_ok=True)
            report.render(x, sr, rep, out / (pathlib.Path(f).stem + ".report.png"))
    if a.json:
        print(json.dumps(reps, indent=1))
    else:
        print(f"{'file':26s} {'dur s':>6s}  {'verdict':9s} {'p_synth':>7s} {'LUFS':>6s} {'peak':>6s} {'onset':>6s} {'centroid':>8s} {'floor':>6s}  flags")
        for r in reps:
            name = pathlib.Path(r["file"]).name
            name = name if len(name) <= 26 else name[:23] + "..."
            print(f"{name:26s} {r['duration_s']:6.2f}  {r['kind']:9s} {r['synthetic_probability']:7.2f} {_fmt(r['lufs']):>6s} "
                  f"{_fmt(r['peak_dbfs']):>6s} {r['onset_s']:6.2f} {r['centroid_hz']:8.0f} {r['noise_floor_dbfs']:6.0f}  {', '.join(r['flags'])}")
    return 0 if reps else 1


if __name__ == "__main__":
    sys.exit(main())
