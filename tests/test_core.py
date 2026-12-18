"""Offline tests: every signal is generated in code."""
import json
import pathlib
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import synth  # noqa: E402
from sfx_forensics import analyze, analyze_array, cli, loudness_lufs  # noqa: E402

SR = 44100


def sine(f=1000.0, dur=2.0, amp=0.1):
    return amp * np.sin(2 * np.pi * f * np.arange(int(dur * SR)) / SR)


def test_lufs_of_a_sine_matches_the_formula():
    # 1 kHz is where K-weighting is about 0 dB, so LUFS ~ 20 log10(A) - 3.01
    for amp in (0.5, 0.1, 0.01):
        assert loudness_lufs(sine(amp=amp)[:, None], SR) == pytest.approx(20 * np.log10(amp) - 3.01, abs=0.1)


def test_lufs_doubles_by_six_db_and_stereo_adds_three():
    a = loudness_lufs(sine(amp=0.1)[:, None], SR)
    assert loudness_lufs(sine(amp=0.2)[:, None], SR) - a == pytest.approx(6.02, abs=0.01)
    both = np.stack([sine(amp=0.1)] * 2, axis=1)
    assert loudness_lufs(both, SR) - a == pytest.approx(3.01, abs=0.01)


def test_gating_ignores_silence():
    x = np.concatenate([sine(), np.zeros(5 * SR)])
    # without gating the 5 s of silence would pull it down by ~5.5 LU
    assert loudness_lufs(x[:, None], SR) == pytest.approx(loudness_lufs(sine()[:, None], SR), abs=0.5)


def test_pure_tone_is_flagged():
    r = analyze_array(sine(440, amp=0.5), SR)
    assert r["kind"] == "pure_tone" and "pure tone" in r["flags"]
    assert r["dominant_hz"] == pytest.approx(440, abs=2)


def test_clipping_is_counted():
    x = np.clip(sine(300, amp=3.0), -1, 1)
    r = analyze_array(x, SR)
    assert "clipped" in r["flags"] and r["clipped_samples"] > 1000
    assert r["peak_dbfs"] == pytest.approx(0, abs=0.01)


def test_onset_of_a_burst():
    rng = np.random.default_rng(0)
    x = np.zeros(2 * SR)
    x[SR // 2: SR // 2 + SR // 2] = rng.standard_normal(SR // 2) * 0.3 * np.exp(-np.arange(SR // 2) / 8000)
    assert analyze_array(x, SR)["onset_s"] == pytest.approx(0.5, abs=0.03)


def test_loop_is_detected_and_a_single_copy_is_not():
    rng = np.random.default_rng(1)
    unit = rng.standard_normal(int(0.6 * SR)) * 0.2
    assert "looped" in analyze_array(np.tile(unit, 3), SR)["flags"]
    assert "looped" not in analyze_array(np.concatenate([unit, np.zeros(SR)]), SR)["flags"]


def test_digital_silence_flag_and_noise_floor():
    x = np.concatenate([np.zeros(SR), sine(300, 0.5, 0.3)])
    assert "digital silence" in analyze_array(x, SR)["flags"]
    rng = np.random.default_rng(2)
    noisy = np.concatenate([sine(300, 0.5, 0.3), np.zeros(SR // 2)]) + rng.standard_normal(SR) * 10 ** (-50 / 20)
    assert -56 < analyze_array(noisy, SR)["noise_floor_dbfs"] < -50


def test_generated_set_is_mostly_classified_right():
    ok = n = 0
    for d in synth.make_set(seed=77, per_class=10):
        got = {"pure_tone": "tone", "synthetic": "synth", "recorded": "recorded"}[analyze_array(d["x"], d["sr"])["kind"]]
        ok += got == d["label"]
        n += 1
    assert ok / n >= 0.8


def test_cli_json_and_table(tmp_path, capsys):
    p = tmp_path / "beep.wav"
    sf.write(p, sine(880, 1.0, 0.3), SR, subtype="PCM_16")
    assert cli.main([str(p), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)[0]
    assert rep["kind"] == "pure_tone" and rep["duration_s"] == pytest.approx(1.0, abs=0.01)
    assert cli.main([str(p)]) == 0
    assert "beep.wav" in capsys.readouterr().out
    assert analyze(p)["sample_rate"] == SR


def test_missing_file_is_reported_not_raised(tmp_path, capsys):
    assert cli.main([str(tmp_path / "nope.wav")]) == 1
    assert "error" in capsys.readouterr().err


def test_report_png_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    p = tmp_path / "a.wav"
    sf.write(p, sine(500, 1.0, 0.3), SR)
    assert cli.main([str(p), "--report", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "a.report.png").stat().st_size > 5000
