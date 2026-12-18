"""Fit the synthetic-vs-recorded logistic model on a training seed and write sfx_forensics/model.json.
Usage: python analysis/fit_model.py [--seed 1] [--per-class 60]. The README accuracy uses other seeds."""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import synth  # noqa: E402
from sfx_forensics import core  # noqa: E402


def fit(X, y, l2=0.05, iters=60):
    """Plain Newton-Raphson logistic regression with an L2 penalty."""
    X1 = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(X1.shape[1])
    reg = l2 * np.eye(len(w))
    reg[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X1 @ w))
        g = X1.T @ (p - y) + reg @ w
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + reg + 1e-6 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-class", type=int, default=60)
    a = ap.parse_args()
    rows, y = [], []
    for d in synth.make_set(a.seed, a.per_class):
        if d["label"] == "tone":
            continue
        m = core.measure(d["x"][:, None], d["sr"])
        rows.append([m["features"][k] for k in core.FEATURES])
        y.append(1.0 if d["label"] == "synth" else 0.0)
    X, y = np.array(rows), np.array(y)
    mean, scale = X.mean(0), X.std(0) + 1e-9
    w = fit((X - mean) / scale, y)
    model = {"bias": float(w[0]), "mean": mean.tolist(), "scale": scale.tolist(), "w": w[1:].tolist(),
             "fitted_on": {"seed": a.seed, "per_class": a.per_class}}
    (HERE.parent / "sfx_forensics" / "model.json").write_text(json.dumps(model, indent=1))
    print("wrote model.json", dict(zip(core.FEATURES, np.round(w[1:], 2))))


if __name__ == "__main__":
    main()
