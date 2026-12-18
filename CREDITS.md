# Credits

No audio is bundled in this repository. Test signals are generated in code (`analysis/synth.py`, `analysis/make_examples.py`).

`analysis/fetch_cc0.py` downloads the files below from Wikimedia Commons at run time into `.cache/cc0/` (git-ignored). The script reads each file's license from the Commons API and keeps only files that say CC0. Source URLs and SHA-256 hashes from the run behind `analysis/results.json` are in `analysis/cc0_sources.json`.

| File | Source page | License |
|---|---|---|
| 156064_marcolo91_bicycle-bell.wav | <https://commons.wikimedia.org/wiki/File:156064_marcolo91_bicycle-bell.wav> | CC0 |
| 25822_heigh-hoo_peace-bell-hiroshima.wav | <https://commons.wikimedia.org/wiki/File:25822_heigh-hoo_peace-bell-hiroshima.wav> | CC0 |
| 457456_rudmer-rotteveel_karabiner-click-02.wav | <https://commons.wikimedia.org/wiki/File:457456_rudmer-rotteveel_karabiner-click-02.wav> | CC0 |
| 619016_mrrap4food_clapping-then-leaving.mp3 | <https://commons.wikimedia.org/wiki/File:619016_mrrap4food_clapping-then-leaving.mp3> | CC0 |
| Bell-ring.flac | <https://commons.wikimedia.org/wiki/File:Bell-ring.flac> | CC0 |
| Bicycle-bell-1.wav | <https://commons.wikimedia.org/wiki/File:Bicycle-bell-1.wav> | CC0 |
| Bicycle-bell-3.wav | <https://commons.wikimedia.org/wiki/File:Bicycle-bell-3.wav> | CC0 |
| Bsumusictech_bike-bell.wav | <https://commons.wikimedia.org/wiki/File:Bsumusictech_bike-bell.wav> | CC0 |
| Clicker_sound.ogg | <https://commons.wikimedia.org/wiki/File:Clicker_sound.ogg> | CC0 |
| Computer_Mouse_Click.wav | <https://commons.wikimedia.org/wiki/File:Computer_Mouse_Click.wav> | CC0 |
| Door_knocker_audio.ogg | <https://commons.wikimedia.org/wiki/File:Door_knocker_audio.ogg> | CC0 |
| Door_open.wav | <https://commons.wikimedia.org/wiki/File:Door_open.wav> | CC0 |
| GLASS_BELL_TAPPING_SOUND.wav | <https://commons.wikimedia.org/wiki/File:GLASS_BELL_TAPPING_SOUND.wav> | CC0 |
| Knock_on_door.wav | <https://commons.wikimedia.org/wiki/File:Knock_on_door.wav> | CC0 |

## Software

numpy, scipy and soundfile (BSD-style licenses) are runtime dependencies. matplotlib (report PNGs), pytest, pyloudnorm and ffmpeg are optional and only used for reports, tests and the loudness comparison; none of them is bundled.

Fonts in the README images (Inter, JetBrains Mono, Pretendard) are loaded from their public CDNs at render time and are not bundled. All three are under the SIL Open Font License.
