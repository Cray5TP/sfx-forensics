"""Builds the README image pages (HTML) in English and Korean from analysis/results.json. Rendering: render.py.
Every number on a page comes from results.json or from running the tool on the generated demo files."""
import html
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent
R = json.loads((ROOT / "analysis" / "results.json").read_text())
sys.path.insert(0, str(ROOT))
from sfx_forensics import core  # noqa: E402

def T(lang, en, ko):
    return ko if lang == "ko" else en


def shell(lang, w, h, css, body, script=""):
    return (f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="common.css"><style>'
            f'.frame{{width:{w}px;height:{h}px}}{css}</style></head><body class="{lang}"><div class="frame">{body}</div>{script}</body></html>')


# ------------------------------------------------------------------ shared numbers
C = R["classification"]
CM = C["confusion"]
CLS = ("tone", "synth", "recorded")
COLOR = {"tone": "var(--tone)", "synth": "var(--synth)", "recorded": "var(--rec)"}


def names(lang):
    return {"tone": T(lang, "pure tone", "순수 톤"), "synth": T(lang, "synthetic", "합성음"), "recorded": T(lang, "recorded", "녹음")}


def pct(v, nd=1):
    return f"{v * 100:.{nd}f}%"


def groups():
    """Accuracy per kind of test sound, from classification.by_family."""
    g = {}
    for k, v in C["by_family"].items():
        label, fam = k.split("/")
        hard = "+floor" in fam or "+quiet" in fam
        key = (label, hard)
        a = g.setdefault(key, [0, 0])
        a[0] += v["correct"]
        a[1] += v["n"]
    return g


def confusion(lang, size=64):
    nm = names(lang)
    cells = ['<div class="cm">', f'<div class="corner">{T(lang, "truth ↓ / predicted →", "정답 ↓ / 판정 →")}</div>']
    cells += [f'<div class="ch" style="color:{COLOR[c]}">{nm[c]}</div>' for c in CLS]
    for r in CLS:
        tot = sum(CM[r].values())
        cells.append(f'<div class="rh" style="color:{COLOR[r]}">{nm[r]}<small>n={tot}</small></div>')
        for c in CLS:
            v = CM[r][c]
            f = v / tot
            if r == c:
                bg = f"color-mix(in srgb, {COLOR[r]} {int(25 + 55 * f)}%, #191919)"
            else:
                bg = f"rgba(255,80,80,{min(0.75, f * 2.2):.2f})" if v else "#191919"
            cells.append(f'<div class="cell" style="background:{bg}"><b>{v}</b><span>{pct(f, 0) if v else "·"}</span></div>')
    cells.append("</div>")
    return "".join(cells)


CM_CSS = """
.cm{display:grid;grid-template-columns:150px repeat(3,1fr);gap:8px;font-family:var(--sans)}
.cm .corner{font:500 12px var(--sans);color:var(--text-tertiary);align-self:end;padding-bottom:6px}
.cm .ch{font:700 17px var(--sans);text-align:center;align-self:end;padding-bottom:6px}
.cm .rh{font:700 17px var(--sans);display:flex;flex-direction:column;justify-content:center}
.cm .rh small{font:400 12px 'JetBrains Mono';color:var(--text-tertiary);margin-top:3px}
.cm .cell{border-radius:10px;border:1px solid var(--line);height:86px;display:flex;flex-direction:column;align-items:center;justify-content:center}
.cm .cell b{font:700 30px 'JetBrains Mono';letter-spacing:-.03em}
.cm .cell span{font:500 13px 'JetBrains Mono';color:var(--text-secondary);margin-top:2px}
"""


# ------------------------------------------------------------------ hero
def hero(lang):
    rec = {c: CM[c][c] / sum(CM[c].values()) for c in CLS}
    nm = names(lang)
    bars = "".join(
        f'<div><div class="row"><span>{nm[c]}</span><b>{pct(rec[c])}</b></div><div class="bar" style="background:{COLOR[c]};width:{rec[c] * 100:.1f}%"></div></div>'
        for c in ("recorded", "tone", "synth"))
    ff = R["loudness"]["ffmpeg"]
    css = """
.frame{padding:64px 72px;display:grid;grid-template-columns:1.25fr 1fr;gap:56px;align-items:center}
h1{font:800 64px/1.05 var(--sans);letter-spacing:-.035em;margin:22px 0 20px}
h1 em{font-style:normal;background:linear-gradient(90deg,var(--synth),var(--warn));-webkit-background-clip:text;color:transparent}
p.sub{font:400 21px/1.45 var(--sans);color:var(--text-secondary);max-width:560px}
.chips{display:flex;flex-wrap:wrap;gap:10px;margin-top:30px}
.stat{padding:36px 36px 30px;position:relative}
.stat .big{font:700 92px/1 'JetBrains Mono';letter-spacing:-.04em;margin:14px 0 10px}
.stat .lbl{font:500 18px/1.4 var(--sans);color:var(--text-primary)}
.stat .note{font:400 14px/1.5 var(--sans);color:var(--text-secondary);margin-top:8px}
.bars{margin-top:22px;display:grid;gap:9px}
.bar{height:12px;border-radius:4px}
.row{display:flex;justify-content:space-between;font:500 13px 'JetBrains Mono';color:var(--text-secondary);margin-bottom:5px}
.row b{color:var(--text-primary);font-weight:500}
.badge{position:absolute;top:22px;right:22px;font:600 12px 'JetBrains Mono';color:#0b0c0e;background:var(--haiku);padding:5px 9px;border-radius:6px}
"""
    body = f"""
<div>
  <div class="eyebrow">sfx-forensics · CPU only</div>
  <h1>{T(lang, "Real recording,<br>or just a <em>synth</em>?", "진짜 녹음일까,<br>그냥 <em>합성음</em>일까?")}</h1>
  <p class="sub">{T(lang, "A small CLI that measures a sound-effect file (loudness, peak, onset, noise floor, clipping, loops) and tells recordings from synthesised sounds.",
                    "효과음 파일의 음량·피크·시작 시점·잡음 바닥·클리핑·반복을 재고, 진짜 녹음인지 합성음인지 판정하는 작은 CLI예요.")}</p>
  <div class="chips">
    <span class="chip"><span class="dot" style="background:var(--rec)"></span>LUFS</span>
    <span class="chip"><span class="dot" style="background:var(--rec)"></span>{T(lang, "true peak", "트루 피크")}</span>
    <span class="chip"><span class="dot" style="background:var(--warn)"></span>{T(lang, "onset", "시작 시점")}</span>
    <span class="chip"><span class="dot" style="background:var(--synth)"></span>{T(lang, "clipping", "클리핑")}</span>
    <span class="chip"><span class="dot" style="background:var(--tone)"></span>{T(lang, "loops", "반복")}</span>
  </div>
</div>
<div class="card stat">
  <span class="badge">{T(lang, "MEASURED", "실측")}</span>
  <div class="eyebrow">{T(lang, f"{C['files']} generated sounds · 5 seeds", f"생성한 소리 {C['files']}개 · 시드 5개")}</div>
  <div class="big">{pct(C['accuracy'])}</div>
  <div class="lbl">{T(lang, "classified correctly as tone, synthetic or recorded", "순수 톤·합성음·녹음으로 맞게 분류")}</div>
  <div class="bars">{bars}</div>
  <div class="note">{T(lang, f"Loudness within {ff['max_abs_diff_lu']:.3f} LU of ffmpeg ebur128. Reproduce:", f"음량은 ffmpeg ebur128과 최대 {ff['max_abs_diff_lu']:.3f} LU 차이예요. 재현:")}
  <span class="mono" style="color:var(--text-primary)">python analysis/bench.py</span></div>
</div>"""
    return shell(lang, 1280, 640, css, body)


# ------------------------------------------------------------------ results (main figure)
def results(lang):
    ff, sp, cc = R["loudness"]["ffmpeg"], R["speed"], R["cc0"]
    css = CM_CSS + """
.frame{padding:48px 56px;display:grid;grid-template-columns:1.1fr 1fr;gap:36px}
h2{font:700 30px/1.15 var(--sans);letter-spacing:-.02em;margin:10px 0 6px}
.sub{font:400 15px/1.45 var(--sans);color:var(--text-secondary);margin-bottom:22px}
.left{padding:30px 30px 24px}
.right{display:grid;gap:16px;grid-template-rows:repeat(3,1fr)}.left .cm .cell{height:112px}
.m{padding:20px 24px;display:flex;align-items:center;gap:22px}
.m .n{font:700 42px/1 'JetBrains Mono';letter-spacing:-.04em;min-width:210px;white-space:nowrap}
.m .t b{display:block;font:600 17px var(--sans)}.m .t span{font:400 13px/1.4 var(--sans);color:var(--text-secondary)}
.foot{position:absolute;left:56px;bottom:18px}
"""
    body = f"""
<div class="card left">
  <div class="eyebrow">{T(lang, "CLASSIFICATION", "분류")}</div>
  <h2>{T(lang, f"{pct(C['accuracy'])} on {C['files']} generated sounds", f"생성한 소리 {C['files']}개에서 {pct(C['accuracy'])}")}</h2>
  <div class="sub">{T(lang, "Seeds 101-105, never used to set thresholds. Hard cases (synthetic with a noise floor, very quiet recordings) are included.",
                      "시드 101~105예요. 기준값을 정할 때 쓰지 않았어요. 잡음 바닥을 더한 합성음, 아주 조용한 녹음 같은 어려운 경우도 넣었어요.")}</div>
  {confusion(lang)}
</div>
<div class="right">
  <div class="card m"><div class="n" style="color:var(--rec)">{ff['max_abs_diff_lu']:.3f} LU</div><div class="t"><b>{T(lang, "max loudness difference", "음량 최대 차이")}</b><span>{T(lang, f"vs ffmpeg ebur128 on {ff['n']} files (mean {ff['mean_abs_diff_lu']:.3f} LU)", f"파일 {ff['n']}개, ffmpeg ebur128 대비 (평균 {ff['mean_abs_diff_lu']:.3f} LU)")}</span></div></div>
  <div class="card m"><div class="n" style="color:var(--warn)">{sp['median_ms']:.0f} ms</div><div class="t"><b>{T(lang, "median time per file", "파일 하나당 중앙값")}</b><span>{T(lang, f"{sp['ms_per_audio_second']:.0f} ms per second of audio, CPU only, {sp['files']} files", f"소리 1초당 {sp['ms_per_audio_second']:.0f} ms, CPU만 사용, 파일 {sp['files']}개")}</span></div></div>
  <div class="card m"><div class="n" style="color:var(--tone)">{cc['called_recorded']} / {cc['files']}</div><div class="t"><b>{T(lang, "real CC0 recordings called recorded", "진짜 CC0 녹음 중 '녹음' 판정")}</b><span>{T(lang, "Wikimedia Commons, fetched at run time; labels from titles, not by ear", "위키미디어 커먼스, 실행할 때 받아요. 정답은 제목 기준이고 귀로 확인하지 않았어요")}</span></div></div>
</div>
<div class="foot">{T(lang, "Test sounds are generated in code; the recording class is a SIMULATED recording chain.", "시험 소리는 코드로 만들어요. 녹음 부류는 녹음 과정을 흉내 낸 SIMULATED 신호예요.")}</div>"""
    return shell(lang, 1280, 720, css, body)


# ------------------------------------------------------------------ figures (640 x 440)
def fig_shell(lang, title, sub, inner, extra_css=""):
    css = CM_CSS + """
.frame{padding:28px 32px}
.eyebrow{margin-bottom:8px}
h3{font:700 22px/1.2 var(--sans);letter-spacing:-.02em}
.sub{font:400 13px/1.45 var(--sans);color:var(--text-secondary);margin:4px 0 16px}
""" + extra_css
    return shell(lang, 640, 440, css, f'<div class="eyebrow">sfx-forensics</div><h3>{title}</h3><div class="sub">{sub}</div>{inner}')


def fig1(lang):
    css = ".cm{grid-template-columns:120px repeat(3,1fr)}.cm .cell{height:80px}"
    return fig_shell(lang, T(lang, f"Confusion matrix, {C['files']} files", f"혼동 행렬, 파일 {C['files']}개"),
                     T(lang, "Rows are the true class, columns what the tool said.", "행은 정답, 열은 도구가 낸 판정이에요."), confusion(lang), css)


def fig2(lang):
    g = groups()
    nm = names(lang)
    rows = [("tone", False, T(lang, "pure sines", "사인파")), ("synth", False, T(lang, "synthetic, clean", "합성음, 깨끗함")),
            ("synth", True, T(lang, "synthetic + noise floor", "합성음 + 잡음 바닥")), ("recorded", False, T(lang, "simulated recording", "녹음 흉내")),
            ("recorded", True, T(lang, "recording, very quiet", "녹음, 아주 조용함"))]
    out = ['<div class="g">']
    for lab, hard, text in rows:
        ok, n = g[(lab, hard)]
        out.append(f'<div class="gl">{text}<small>n={n}</small></div><div class="gb"><div style="width:{ok / n * 100:.1f}%;background:{COLOR[lab]}"></div></div><div class="gv">{pct(ok / n)}</div>')
    out.append("</div>")
    css = """.g{display:grid;grid-template-columns:190px 1fr 62px;gap:14px 12px;align-items:center;margin-top:6px}
.gl{font:600 15px var(--sans)}.gl small{display:block;font:400 11px 'JetBrains Mono';color:var(--text-tertiary);margin-top:2px}
.gb{height:18px;background:#222;border-radius:5px;overflow:hidden}.gb div{height:100%;border-radius:5px}
.gv{font:600 15px 'JetBrains Mono';text-align:right}"""
    return fig_shell(lang, T(lang, "Accuracy by kind of sound", "소리 종류별 정확도"),
                     T(lang, "Adding a mic-like noise floor to a synth is what fools it.", "합성음에 마이크 같은 잡음 바닥을 더하면 가장 많이 틀려요."), "".join(out), css)


def fig3(lang):
    L = R["loudness"]
    rows = [("ffmpeg ebur128", L["ffmpeg"]), ("pyloudnorm, DeMan filter", L["pyloudnorm_deman"]), ("pyloudnorm, default filter", L["pyloudnorm"])]
    top = max(r[1]["max_abs_diff_lu"] for r in rows)
    out = ['<div class="g">']
    for name, s in rows:
        out.append(f'<div class="gl">{name}<small>n={s["n"]} · {T(lang, "mean", "평균")} {s["mean_abs_diff_lu"]:.3f} LU</small></div>'
                   f'<div class="gb"><div style="width:{max(s["max_abs_diff_lu"] / top * 100, 0.8):.1f}%;background:var(--rec)"></div></div>'
                   f'<div class="gv">{s["max_abs_diff_lu"]:.3f}</div>')
    out.append("</div>")
    css = """.g{display:grid;grid-template-columns:200px 1fr 62px;gap:18px 12px;align-items:center;margin-top:10px}
.gl{font:600 15px var(--sans)}.gl small{display:block;font:400 11px 'JetBrains Mono';color:var(--text-tertiary);margin-top:2px}
.gb{height:18px;background:#222;border-radius:5px;overflow:hidden}.gb div{height:100%;border-radius:5px}
.gv{font:600 15px 'JetBrains Mono';text-align:right}
.note{font:400 12px/1.5 var(--sans);color:var(--text-secondary);margin-top:22px}"""
    note = T(lang, "Bars: largest absolute difference in LU. Files: generated mono 44.1 kHz, generated stereo 48 kHz, and the CC0 recordings. pyloudnorm's default filter uses rounded constants (1500 Hz, 4 dB); why it still differs by up to 0.67 LU with the DeMan filter I did not investigate.",
             "막대는 LU 단위 최대 절대 차이예요. 파일: 생성한 모노 44.1 kHz, 생성한 스테레오 48 kHz, CC0 녹음. pyloudnorm 기본 필터는 반올림한 상수(1500 Hz, 4 dB)를 써요. DeMan 필터에서도 최대 0.67 LU 차이가 나는 이유는 따져 보지 않았어요.")
    return fig_shell(lang, T(lang, "Loudness agreement (LU)", "음량 일치도 (LU)"),
                     T(lang, "How far this tool's integrated LUFS is from other meters.", "이 도구의 통합 LUFS가 다른 측정기와 얼마나 다른지예요."),
                     "".join(out) + f'<div class="note">{note}</div>', css)


def fig4(lang):
    d, t = np.array(R["speed"]["durations_s"]), np.array(R["speed"]["times_ms"])
    W, H, ml, mb = 580, 270, 46, 34
    xs = lambda v: ml + v / max(d.max(), 4.5) * (W - ml - 10)  # noqa: E731
    ys = lambda v: H - mb - v / (t.max() * 1.05) * (H - mb - 8)  # noqa: E731
    svg = [f'<svg width="{W}" height="{H}">']
    for tick in range(0, int(t.max()) + 1, 20):
        svg.append(f'<line x1="{ml}" x2="{W - 10}" y1="{ys(tick):.1f}" y2="{ys(tick):.1f}" stroke="#2a2a2a"/><text x="{ml - 8}" y="{ys(tick) + 4:.1f}" fill="#9c9c9c" font-size="11" text-anchor="end" font-family="JetBrains Mono">{tick}</text>')
    for tick in range(0, 5):
        svg.append(f'<text x="{xs(tick):.1f}" y="{H - 14}" fill="#9c9c9c" font-size="11" text-anchor="middle" font-family="JetBrains Mono">{tick}s</text>')
    for a, b in zip(d, t):
        svg.append(f'<circle cx="{xs(a):.1f}" cy="{ys(b):.1f}" r="3" fill="#d28e05" fill-opacity=".55"/>')
    med = R["speed"]["median_ms"]
    svg.append(f'<line x1="{ml}" x2="{W - 10}" y1="{ys(med):.1f}" y2="{ys(med):.1f}" stroke="#00a888" stroke-dasharray="5 4"/><text x="{W - 12}" y="{ys(med) - 6:.1f}" fill="#00a888" font-size="12" text-anchor="end" font-family="JetBrains Mono">{T(lang, "median", "중앙값")} {med:.0f} ms</text>')
    svg.append(f'<text x="{ml}" y="12" fill="#9c9c9c" font-size="11" font-family="JetBrains Mono">ms</text></svg>')
    return fig_shell(lang, T(lang, "Analysis time per file", "파일당 분석 시간"),
                     T(lang, f"{R['speed']['files']} generated files, CPU only. Longer sound, more time (roughly linear).", f"생성한 파일 {R['speed']['files']}개, CPU만 사용. 소리가 길수록 시간이 늘어요 (대략 비례)."), "".join(svg))


# ------------------------------------------------------------------ demo data for the GIFs
def demo_reports():
    """Run the real tool on the generated demo files; returns list of dicts with envelope + report."""
    sys.path.insert(0, str(ROOT / "analysis"))
    import make_examples  # noqa: E402
    out = []
    for name in ("sine_beep.wav", "laser_zap.wav", "door_knock.wav"):
        x = np.clip(make_examples.build()[name], -1, 1)
        rep = core.analyze_array(x, make_examples.SR, name)
        step = max(len(x) // 220, 1)
        blocks = x[: len(x) // step * step].reshape(-1, step)
        rep["env"] = [[round(float(a), 3), round(float(b), 3)] for a, b in zip(blocks.min(1), blocks.max(1))]
        out.append(rep)
    return out


def flow(lang):
    nm = {"recorded": T(lang, "RECORDED", "녹음"), "synthetic": T(lang, "SYNTHETIC", "합성음"), "pure_tone": T(lang, "PURE TONE", "순수 톤")}
    scenes = []
    for r in demo_reports():
        scenes.append({"name": pathlib.Path(r["file"]).name, "kind": r["kind"], "verdict": nm[r["kind"]], "env": r["env"], "dur": r["duration_s"],
                       "rows": [["LUFS", f"{r['lufs']:.1f}"], ["peak", f"{r['peak_dbfs']:.1f} dBFS"], ["onset", f"{r['onset_s']:.2f} s"],
                                [T(lang, "noise floor", "잡음 바닥"), f"{max(r['noise_floor_dbfs'], -120):.0f} dBFS"], [T(lang, "centroid", "중심 주파수"), f"{r['centroid_hz']:.0f} Hz"]],
                       "flags": [{"pure tone": T(lang, "pure tone", "순수 톤"), "clipped": T(lang, "clipped", "클리핑"), "digital silence": T(lang, "digital silence", "무음 구간"),
                                  "looped": T(lang, "looped", "반복"), "noisy": T(lang, "noisy", "잡음 많음"), "dc offset": "DC offset", "very quiet": T(lang, "very quiet", "아주 작음"),
                                  "very short": T(lang, "very short", "아주 짧음")}.get(f, f) for f in r["flags"]],
                       "p": round(r["synthetic_probability"], 2)})
    css = """
.frame{padding:40px 48px}
.top{display:flex;justify-content:space-between;align-items:center}
.top .file{font:600 20px 'JetBrains Mono'}
.wave{margin-top:18px;height:210px;padding:0;position:relative;overflow:hidden}
canvas{width:100%;height:100%;display:block}
.bottom{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:22px}
.mrow{display:flex;justify-content:space-between;padding:9px 0;border-bottom:1px solid var(--line);font:500 17px var(--sans);transition:none}
.mrow b{font:600 17px 'JetBrains Mono'}
.mrow span{color:var(--text-secondary)}
.verd{display:flex;flex-direction:column;justify-content:center;align-items:flex-start;gap:12px}
.stamp{font:800 52px/1 var(--sans);letter-spacing:-.03em}
.prob{font:500 15px 'JetBrains Mono';color:var(--text-secondary)}
.fl{display:flex;gap:8px;flex-wrap:wrap}.fl span{padding:6px 11px;border-radius:8px;background:#2a1d10;border:1px solid #5a3a14;color:#ffb26b;font:600 14px var(--sans)}
"""
    body = f"""<div class="top"><div class="eyebrow">sfx-forensics</div><div class="file" id="fn"></div></div>
<div class="card wave"><canvas id="c" width="1728" height="420"></canvas></div>
<div class="bottom"><div id="rows"></div><div class="verd"><div class="stamp" id="st"></div><div class="prob" id="pr"></div><div class="fl" id="fl"></div></div></div>"""
    script = f"""<script>
const S={json.dumps(scenes, ensure_ascii=False)};
const COL={{recorded:'#00a888',synthetic:'#e76624',pure_tone:'#338ced'}};
const SC=3.0, cv=document.getElementById('c'), cx=cv.getContext('2d');
function render(t){{
  const i=Math.min(Math.floor(t/SC),S.length-1), s=S[i], lt=t-i*SC, col=COL[s.kind];
  const p=Math.min(lt/1.3,1), W=cv.width, H=cv.height;
  cx.clearRect(0,0,W,H); cx.fillStyle='#191919'; cx.fillRect(0,0,W,H);
  cx.strokeStyle='#2c2c2c'; cx.beginPath(); cx.moveTo(0,H/2); cx.lineTo(W,H/2); cx.stroke();
  const n=s.env.length; cx.fillStyle=col;
  for(let k=0;k<n*p;k++){{const [a,b]=s.env[k],x=k/n*W; cx.fillRect(x,H/2-b*H*0.46,W/n+0.6,Math.max((b-a)*H*0.46,2));}}
  if(p<1){{cx.fillStyle='#efefef'; cx.fillRect(p*W,0,3,H);}}
  document.getElementById('fn').textContent=s.name;
  let h=''; s.rows.forEach((r,j)=>{{const on=lt>1.3+j*0.15; h+=`<div class="mrow" style="opacity:${{on?1:0}}"><span>${{r[0]}}</span><b>${{r[1]}}</b></div>`;}});
  document.getElementById('rows').innerHTML=h;
  const v=lt>2.1; const st=document.getElementById('st'); st.textContent=v?s.verdict:''; st.style.color=col;
  document.getElementById('pr').textContent=v?'{T(lang, "synthetic probability", "합성일 확률")} '+s.p.toFixed(2):'';
  document.getElementById('fl').innerHTML=lt>2.3?s.flags.map(f=>`<span>${{f}}</span>`).join(''):'';
}}
render(0);
</script>"""
    return shell(lang, 960, 540, css, body, script)


def terminal():
    """Run the real commands in a scratch folder and replay their output."""
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
        c1 = subprocess.run([sys.executable, str(ROOT / "analysis" / "make_examples.py"), "demo"], cwd=tmp, capture_output=True, text=True, env=env).stdout
        files = ["demo/" + n for n in sorted(os.listdir(pathlib.Path(tmp) / "demo"))]
        c2 = subprocess.run([sys.executable, "-m", "sfx_forensics", *files], cwd=tmp, capture_output=True, text=True, env=env).stdout
    col = lambda line: (line.replace("pure_tone", "<span class='b'>pure_tone</span>").replace(" recorded ", " <span class='p'>recorded</span> ")  # noqa: E731
                        .replace("synthetic ", "<span class='o'>synthetic</span> "))
    lines = c2.rstrip("\n").split("\n")
    out2 = f"<span class='d'>{html.escape(lines[0])}</span>\n" + "\n".join(col(html.escape(l)) for l in lines[1:])
    return [["cmd", "python analysis/make_examples.py demo"], ["out", html.escape(c1.strip())],
            ["cmd", "python -m sfx_forensics demo/*.wav"], ["out", out2]]


def terminal_page():
    css = """
.frame{padding:28px}
.win{height:100%;display:flex;flex-direction:column;overflow:hidden}
.bar{height:38px;display:flex;align-items:center;gap:8px;padding:0 14px;border-bottom:1px solid var(--line)}
.bar i{width:12px;height:12px;border-radius:50%;background:#3a3a3a}
.bar span{margin-left:10px;font:500 12px 'JetBrains Mono';color:var(--text-tertiary)}
pre{flex:1;padding:18px 20px;font:400 12px/1.62 'JetBrains Mono';color:#cfcfcf;white-space:pre;overflow:hidden}
.p{color:var(--haiku)} .c{color:var(--text-primary)} .d{color:var(--text-tertiary)} .o{color:var(--sonnet)} .b{color:var(--opus)}
.cur{display:inline-block;width:8px;height:16px;background:#cfcfcf;vertical-align:-3px}"""
    body = '<div class="card win"><div class="bar"><i></i><i></i><i></i><span>~ — bash</span></div><pre id="t"></pre></div>'
    script = f"""<script>
const L={json.dumps(terminal(), ensure_ascii=False)};
const CPS=34, PAUSE=0.7; const plan=[]; let t0=0.5;
for(const [k,s] of L){{ if(k=="cmd"){{plan.push([k,s,t0,t0+s.length/CPS]);t0+=s.length/CPS+0.35;}} else {{plan.push([k,s,t0,t0]);t0+=PAUSE+(s.split("\\n").length>4?2.6:0.3);}} }}
function esc(x){{return x.replace(/&/g,"&amp;").replace(/</g,"&lt;")}}
function render(t){{
  let h="",typing=false;
  for(const [k,s,a,b] of plan){{
    if(t<a) break;
    if(k=="cmd"){{const n=Math.min(s.length,Math.floor((t-a)*CPS)); h+=`<span class='p'>$</span> <span class='c'>${{esc(s.slice(0,n))}}</span>`; if(n<s.length){{typing=true;break;}} h+="\\n";}}
    else h+=s+"\\n";
  }}
  if(!typing) h+=`<span class='p'>$</span> `;
  h+=`<span class="cur" style="opacity:${{typing||Math.floor(t*2)%2==0?1:0}}"></span>`;
  document.getElementById('t').innerHTML=h;
}}
render(0);
</script>"""
    return shell("en", 960, 600, css, body, script)


# ------------------------------------------------------------------ before / after (composed from analysis/before_after.py)
def before_after(lang, files):
    """files: list of (raw_png, report_png) names in assets/src/ba/."""
    css = """
.frame{width:1600px;height:auto;padding:36px 40px 30px;background:#101113}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:32px}
.col h2{font:700 30px var(--sans);letter-spacing:-.02em;margin-bottom:4px}
.col .cap{font:400 15px/1.45 var(--sans);color:var(--text-secondary);margin-bottom:14px;min-height:44px}
.col img{display:block;width:100%;border-radius:10px;border:1px solid var(--line);margin-bottom:12px}
.before h2{color:#9c9c9c}.after h2{color:var(--rec)}
"""
    left = "".join(f'<img src="ba/{a}">' for a, _ in files)
    right = "".join(f'<img src="ba/{b}">' for _, b in files)
    body = f"""<div class="cols">
<div class="col before"><h2>{T(lang, "Before", "이전")}</h2><div class="cap">{T(lang, "Raw waveform view of three files. You see the level, but not which one is a recording or what is wrong with it.", "파일 3개의 파형만 본 모습이에요. 크기는 보여도 어느 것이 녹음인지, 무엇이 문제인지는 안 보여요.")}</div>{left}</div>
<div class="col after"><h2>{T(lang, "After", "이후")}</h2><div class="cap">{T(lang, "The tool's own report for the same three files: verdict, loudness, onset, noise floor, centroid and flags such as clipped or looped.", "같은 파일 3개에 대한 도구의 실제 리포트예요. 판정, 음량, 시작 시점, 잡음 바닥, 중심 주파수, 클리핑·반복 같은 표시가 나와요.")}</div>{right}</div>
</div>"""
    return shell(lang, 1600, 100, css, body)


PAGES = {"hero": (hero, (1280, 640)), "results": (results, (1280, 720)), "fig1-confusion": (fig1, (640, 440)), "fig2-accuracy": (fig2, (640, 440)),
         "fig3-loudness": (fig3, (640, 440)), "fig4-speed": (fig4, (640, 440))}
