"""The whole page in one file, to look at before it goes online.

    .venv/Scripts/python.exe scripts/preview.py OUT.html

It opens from the disk and needs no internet. Guesses aren't counted there.
"""

import argparse
import base64
import json
import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"
PHOTO = "const address = (pair, side, kind = \"\") => `photos/${pair.id}-${side}${kind}.webp`;"
IN_FILE = "const address = (pair, side, kind = \"\") => window.PHOTOS[`${pair.id}-${side}${kind}.webp`];"


def data_uri(path: Path, kind: str) -> str:
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def swap(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"the page has changed: {old[:60]!r} is there {text.count(old)} times")
    return text.replace(old, new)


def build() -> str:
    page = (SITE / "index.html").read_text(encoding="utf-8")
    styles = swap((SITE / "style.css").read_text(encoding="utf-8"), 'url("fonts/overpass.woff2")',
                  f'url("{data_uri(SITE / "fonts" / "overpass.woff2", "font/woff2")}")')
    code = swap((SITE / "game.js").read_text(encoding="utf-8"), PHOTO, IN_FILE)
    photos = {path.name: data_uri(path, "image/webp") for path in sorted((SITE / "photos").glob("*.webp"))}
    page = swap(page, '<link rel="preload" href="fonts/overpass.woff2" as="font" type="font/woff2" crossorigin>\n', "")
    page = swap(page, '<link rel="icon" href="favicon.svg" type="image/svg+xml">\n', "")
    page = swap(page, '<link rel="stylesheet" href="style.css">', f"<style>{styles}</style>")
    page = re.sub(r'src="photos/([\w-]+\.webp)"', lambda found: f'src="{photos[found[1]]}"', page)
    game = json.dumps(json.loads((SITE / "data" / "game.json").read_bytes()))
    # from the disk nothing can be fetched, so the data comes along and the counter stays silent
    inside = (f"<script>window.PHOTOS = {json.dumps({k: v for k, v in photos.items() if not k.startswith('fail')})};\n"
              f"const GAME = {game};\nwindow.fetch = async (address) => address === 'data/game.json' ? Response.json(GAME) "
              ": new Response(null, { status: 503 });</script>\n")
    page = swap(page, '<script type="module" src="live.js"></script>\n', "")  # the live record needs the internet
    return swap(page, '<script type="module" src="game.js"></script>',
                f"{inside}<script type=\"module\">\n{code}\n</script>")


def main() -> None:
    parser = argparse.ArgumentParser(description="Put the whole page into one file.")
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.parent.mkdir(parents=True, exist_ok=True)
    page = build()
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {out}: {len(page) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
