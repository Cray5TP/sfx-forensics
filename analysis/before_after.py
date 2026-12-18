"""Builds assets/before-after.png (+ .ko.png): raw waveform view vs the tool's annotated report of the same three files.
  python analysis/before_after.py        (needs matplotlib and playwright)"""
import pathlib
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "assets" / "src"))
import make_examples  # noqa: E402
import pages  # noqa: E402
import render  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from sfx_forensics import core, report  # noqa: E402

PICK = ["door_knock.wav", "scrape_loop.wav", "clipped_boom.wav"]
BA = ROOT / "assets" / "src" / "ba"


def raw_view(x, sr, name, out):
    """What a plain waveform viewer shows: the samples and a time axis, nothing else."""
    fig, ax = plt.subplots(figsize=(12, 5.4), dpi=100, facecolor="#191919")
    ax.set_facecolor("#191919")
    t = np.arange(len(x)) / sr
    ax.plot(t, x, color="#8a8a8a", lw=0.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlim(0, t[-1])
    ax.tick_params(colors="#9c9c9c", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#2c2c2c")
    ax.set_title(name, color="#efefef", fontsize=12, fontweight="bold", loc="left")
    fig.savefig(out, facecolor="#191919")
    plt.close(fig)


def main():
    BA.mkdir(parents=True, exist_ok=True)
    sigs = make_examples.build()
    files = []
    for name in PICK:
        x = np.clip(sigs[name], -1, 1)
        stem = name[:-4]
        raw_view(x, make_examples.SR, name, BA / f"{stem}.raw.png")
        rep = core.analyze_array(x[:, None], make_examples.SR, name)
        report.render(x[:, None], make_examples.SR, rep, BA / f"{stem}.report.png")
        print(name, rep["kind"], rep["flags"])
        files.append((f"{stem}.raw.png", f"{stem}.report.png"))
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(device_scale_factor=1)
        for lang in ("en", "ko"):
            path = render.write_html("before-after", pages.before_after(lang, files), lang)
            render.still(pg, path, ROOT / "assets" / f"before-after{render.SUFFIX[lang]}.png", 1600)
        b.close()


if __name__ == "__main__":
    main()
