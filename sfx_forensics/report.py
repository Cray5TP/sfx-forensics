"""Annotated PNG report for one file: waveform with markers, spectrogram, verdict and numbers (needs matplotlib)."""
import numpy as np
from scipy import signal

BG, PANEL, TXT, DIM = "#0b0c0e", "#191919", "#efefef", "#9c9c9c"
KIND_COLOR = {"recorded": "#00a888", "synthetic": "#e76624", "pure_tone": "#338ced"}


def render(x, sr, rep, out_png, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = x.mean(axis=1) if x.ndim > 1 else x
    t = np.arange(len(m)) / sr
    col = KIND_COLOR[rep["kind"]]
    fig = plt.figure(figsize=(12, 5.4), dpi=100, facecolor=BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.6, 1], height_ratios=[1, 1], left=0.05, right=0.98, top=0.9, bottom=0.09, hspace=0.28, wspace=0.08)
    aw, asg, atx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    for a in (aw, asg):
        a.set_facecolor(PANEL)
        a.tick_params(colors=DIM, labelsize=8)
        for s in a.spines.values():
            s.set_color("#2c2c2c")

    step = max(len(m) // 4000, 1)  # min/max envelope keeps the plot light
    n = len(m) // step
    blocks = m[: n * step].reshape(n, step)
    tt = t[: n * step : step]
    aw.fill_between(tt, blocks.min(1), blocks.max(1), color=col, lw=0.4)
    aw.axhline(0, color="#2c2c2c", lw=0.6)
    floor = 10 ** (rep["noise_floor_dbfs"] / 20)
    aw.axhline(floor, color=DIM, lw=0.7, ls="--")
    aw.axhline(-floor, color=DIM, lw=0.7, ls="--")
    aw.axvline(rep["onset_s"], color="#d28e05", lw=1.2)
    aw.text(rep["onset_s"], 1.03, f" onset {rep['onset_s']:.2f} s", color="#d28e05", fontsize=8, va="bottom", transform=aw.get_xaxis_transform())
    idx = np.where(np.abs(m) >= 0.999)[0]
    if len(idx):
        aw.plot(t[idx[:: max(len(idx) // 200, 1)]], np.sign(m[idx[:: max(len(idx) // 200, 1)]]), "o", color="#ff4d4d", ms=3)
    aw.set_xlim(0, t[-1] if len(t) else 1)
    aw.set_ylim(-1.05, 1.05)
    aw.set_ylabel("amplitude", color=DIM, fontsize=8)

    f, ts, S = signal.spectrogram(m, sr, nperseg=1024, noverlap=768)
    S = 10 * np.log10(S + 1e-12)
    asg.pcolormesh(ts, f / 1000, S, vmin=S.max() - 90, vmax=S.max(), cmap="magma", shading="auto", rasterized=True)
    asg.axhline(rep["centroid_hz"] / 1000, color="#00e0b8", lw=1)
    asg.text(0.995, rep["centroid_hz"] / 1000, f"centroid {rep['centroid_hz'] / 1000:.1f} kHz ", color="#00e0b8", fontsize=8,
             ha="right", va="bottom", transform=asg.get_yaxis_transform())
    asg.set_ylabel("kHz", color=DIM, fontsize=8)
    asg.set_xlabel("seconds", color=DIM, fontsize=8)

    atx.axis("off")
    verdict = {"recorded": "RECORDED", "synthetic": "SYNTHETIC", "pure_tone": "PURE TONE"}[rep["kind"]]
    atx.text(0, 0.98, verdict, color=col, fontsize=22, fontweight="bold", va="top")
    atx.text(0, 0.89, f"synthetic probability {rep['synthetic_probability']:.2f}", color=DIM, fontsize=9, va="top")
    rows = [("loudness", f"{rep['lufs']:.1f} LUFS"), ("peak", f"{rep['peak_dbfs']:.1f} dBFS"), ("true peak", f"{rep['true_peak_dbtp']:.1f} dBTP"),
            ("duration", f"{rep['duration_s']:.2f} s"), ("noise floor", f"{rep['noise_floor_dbfs']:.0f} dBFS"),
            ("centroid", f"{rep['centroid_hz']:.0f} Hz"), ("rolloff 95%", f"{rep['rolloff95_hz']:.0f} Hz"),
            ("clipped", f"{rep['clipped_samples']} samples")]
    for i, (k, v) in enumerate(rows):
        y = 0.79 - i * 0.058
        atx.text(0, y, k, color=DIM, fontsize=10, va="top")
        atx.text(1, y, v, color=TXT, fontsize=10, va="top", ha="right", family="monospace")
    atx.text(0, 0.30, "flags", color=DIM, fontsize=10, va="top")
    for i, fl in enumerate(rep["flags"] or ["none"]):
        atx.text(0, 0.24 - i * 0.052, ("- " + fl), color="#ff9f4d" if rep["flags"] else DIM, fontsize=10, va="top")
    fig.text(0.05, 0.955, title or rep["file"].replace("\\", "/").split("/")[-1], color=TXT, fontsize=12, fontweight="bold", va="center")
    fig.savefig(out_png, facecolor=BG)
    plt.close(fig)
