"""Write five generated demo sounds (no third-party audio): python analysis/make_examples.py [out_dir]"""
import pathlib
import sys

import numpy as np
import soundfile as sf

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import synth  # noqa: E402

SR = synth.SR


def build():
    """Return {file name: float signal}."""
    rng = np.random.default_rng(2026)
    t = np.arange(int(1.2 * SR)) / SR
    beep = synth._fade(0.8 * np.sin(2 * np.pi * 880 * t), 10)
    zap = synth._pad(synth._zap(np.random.default_rng(5))[0] * 0.7, rng, 0.1, 0.2)
    while True:  # first simulated impact recording from this seed
        door, fam = synth.make_recorded(rng)
        if fam == "impact":
            break
    while True:  # a simulated scrape recording, cut to 0.9 s and looped three times
        scrape, fam = synth.make_recorded(rng)
        if fam.startswith("scrape"):
            break
    wind = np.tile(scrape[int(0.3 * SR): int(1.2 * SR)], 3)
    boom = np.clip(synth._noise_burst(np.random.default_rng(3))[0] / 0.25, -1, 1)
    boom = synth._pad(boom * 0.999, rng, 0.2, 0.3)
    return {"sine_beep.wav": beep, "laser_zap.wav": zap, "door_knock.wav": door, "scrape_loop.wav": wind, "clipped_boom.wav": np.clip(boom * 1.001, -1, 1)}


def main(out="demo"):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, x in build().items():
        sf.write(out / name, np.clip(x, -1, 1), SR, subtype="PCM_16")
    print(f"wrote {len(build())} files to {out}/")


if __name__ == "__main__":
    main(*sys.argv[1:2])
