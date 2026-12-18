"""Download a few CC0 sound effects from Wikimedia Commons at run time (never bundled) and record their sources.
Each file's license is read from the Commons API and only files that say CC0 are kept.
Usage: python analysis/fetch_cc0.py [--out .cache/cc0]   -> writes analysis/cc0_sources.json. Offline: exits 0 with nothing."""
import argparse
import hashlib
import json
import pathlib
import time
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).parent
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "sfx-forensics-bench/0.1 (https://github.com/Cray5TP/sfx-forensics)"}
# Field recordings of everyday objects. Labelled "recorded" from their titles and Commons descriptions (not listened to).
TITLES = [
    "Door open.wav", "Door knocker audio.ogg", "Knock on door.wav", "Bicycle-bell-1.wav", "Bicycle-bell-3.wav",
    "Bell-ring.flac", "Bsumusictech bike-bell.wav", "156064 marcolo91 bicycle-bell.wav",
    "457456 rudmer-rotteveel karabiner-click-02.wav", "Computer Mouse Click.wav", "Clicker sound.ogg",
    "GLASS BELL TAPPING SOUND.wav", "25822 heigh-hoo peace-bell-hiroshima.wav", "619016 mrrap4food clapping-then-leaving.mp3",
]


def _get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def fetch(out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q = urllib.parse.urlencode({"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "url|size|sha1|extmetadata",
                                "titles": "|".join("File:" + t for t in TITLES)})
    try:
        pages = json.loads(_get(f"{API}?{q}"))["query"]["pages"].values()
    except OSError as err:
        print("offline, skipping CC0 download:", err)
        return []
    got = []
    for pg in sorted(pages, key=lambda p: p["title"]):
        ii = (pg.get("imageinfo") or [None])[0]
        lic = ii and ii["extmetadata"].get("LicenseShortName", {}).get("value")
        if lic != "CC0":
            print("skip (license is", lic, "):", pg["title"])
            continue
        dest = out_dir / pg["title"].split(":", 1)[1].replace(" ", "_")
        if not dest.exists():
            time.sleep(1.5)  # be polite to the server
            dest.write_bytes(_get(ii["url"]))
        got.append({"file": dest.name, "title": pg["title"], "page": ii["descriptionurl"] if "descriptionurl" in ii else
                    "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(pg["title"].replace(" ", "_")),
                    "url": ii["url"], "license": lic, "bytes": ii["size"], "sha1": ii["sha1"],
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "label": "recorded"})
    (HERE / "cc0_sources.json").write_text(json.dumps(got, indent=1))
    print(f"{len(got)} CC0 files in {out_dir}")
    return got


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / ".cache" / "cc0"))
    fetch(ap.parse_args().out)
