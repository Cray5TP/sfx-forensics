"""Writes the HTML pages (English + Korean) and renders PNG stills and GIFs with Playwright + ffmpeg.
  python assets/src/render.py            # everything
  python assets/src/render.py hero flow  # only some
Needs: playwright (+ chromium), ffmpeg on PATH, and analysis/results.json from analysis/bench.py."""
import pathlib
import shutil
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent
sys.path.insert(0, str(HERE))
import pages  # noqa: E402

GIFS = {"flow": (pages.flow, 960, 540, 9.0), "terminal": (None, 960, 600, 13.0)}
FPS = 15
FFMPEG = shutil.which("ffmpeg")
SUFFIX = {"en": "", "ko": ".ko"}


def write_html(name, html, lang):
    p = HERE / f"{name}{SUFFIX[lang]}.html"
    p.write_text(html, encoding="utf-8")
    return p


def still(page, html_path, png, w, h=None):
    page.set_viewport_size({"width": w, "height": h or 800})
    page.goto(html_path.as_uri())
    page.wait_for_load_state("networkidle")
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(400)
    if h is None:  # full-page height
        h = page.evaluate("document.querySelector('.frame').getBoundingClientRect().height")
        page.set_viewport_size({"width": w, "height": int(h) + 1})
    page.screenshot(path=str(png), clip={"x": 0, "y": 0, "width": w, "height": h})
    print("wrote", png.name)


def gif(page, html_path, out, w, h, dur):
    page.set_viewport_size({"width": w, "height": h})
    page.goto(html_path.as_uri())
    page.wait_for_load_state("networkidle")
    page.evaluate("document.fonts.ready")
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(int(dur * FPS)):
            page.evaluate(f"render({i / FPS})")
            page.screenshot(path=f"{tmp}/f{i:04d}.png")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png", "-vf",
                        "split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                        "-loop", "0", str(out)], check=True)
    print("wrote", out.name, out.stat().st_size // 1024, "KB")


def main(only):
    todo = lambda n: not only or n in only  # noqa: E731
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(device_scale_factor=2)
        for name, (fn, (w, h)) in pages.PAGES.items():
            if todo(name):
                for lang in ("en", "ko"):
                    still(pg, write_html(name, fn(lang), lang), OUT / f"{name}{SUFFIX[lang]}.png", w, h)
        pg1 = b.new_page(device_scale_factor=1)
        for name, (fn, w, h, dur) in GIFS.items():
            if todo(name):
                for lang in ("en",) if name == "terminal" else ("en", "ko"):
                    html = pages.terminal_page() if name == "terminal" else fn(lang)
                    gif(pg1, write_html(name, html, lang), OUT / f"{name}{SUFFIX[lang]}.gif", w, h, dur)
        b.close()


if __name__ == "__main__":
    main(sys.argv[1:])
