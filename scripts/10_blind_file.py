"""Step 10: the one-file page I play the pairs on, before seeing any answer.

    .venv/Scripts/python.exe scripts/10_blind_file.py OUT.html

It needs data/game/pairs.json from step 9. The file works without internet and
holds no answer, date, place or model output: only the photos, random ids and
how many days apart they are. It saves river-answers.json, which step 11 reads.
"""

import argparse
import base64
import io
import json
import sys
from pathlib import Path

from PIL import Image

from unseen_river import game_pairs, sampling, store

ROOT = Path(__file__).resolve().parents[1]
PAGE, SCRIPT = ROOT / "play" / "blind.html", ROOT / "play" / "blind.js"
WIDTH, QUALITY = 720, 82
LARGEST = 50_000_000  # bytes


def photo_bytes(photo: Image.Image) -> bytes:
    """A WebP of the usual width, made from the pixels alone, so nothing hidden comes along."""
    pixels = Image.frombytes("RGB", photo.size, photo.convert("RGB").tobytes())
    if pixels.width != WIDTH:
        pixels = pixels.resize((WIDTH, round(photo.height * WIDTH / photo.width)), Image.Resampling.LANCZOS)
    saved = io.BytesIO()
    pixels.save(saved, "WEBP", quality=QUALITY, method=6)
    return saved.getvalue()


def build(pairs: list[dict], load) -> str:
    """The page. load(cam_id, name, masked) gives a photo."""
    shown = []
    for pair in pairs:
        entry = dict(id=pair["pair_id"],
                     days=game_pairs.days_apart(*(sampling.taken_at(pair[key]) for key in ("name_a", "name_b")))[0])
        for key, name, masked in (("a", "name_a", True), ("b", "name_b", True),
                                  ("original_a", "name_a", False), ("original_b", "name_b", False)):
            data = photo_bytes(load(pair["cam_id"], pair[name], masked))
            entry[key] = "data:image/webp;base64," + base64.b64encode(data).decode()
        shown.append(entry)
    page = PAGE.read_text(encoding="utf-8")
    return (page.replace("SCRIPT_GOES_HERE", SCRIPT.read_text(encoding="utf-8"))
            .replace("PAIRS_GO_HERE", json.dumps(shown)))


def check_size(page: str) -> None:
    size = len(page.encode())
    if size > LARGEST:
        sys.exit(f"The page would be {size / 1e6:.0f} MB, over the limit of {LARGEST / 1e6:.0f} MB.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make the page the pairs are first played on.")
    parser.add_argument("out", type=Path)
    out = parser.parse_args(argv).out
    pairs = store.read_json(store.DATA / "game" / "pairs.json", None)
    if pairs is None:
        sys.exit("There are no pairs yet: run scripts/09_pick_pairs.py first.")
    store.unlock_final()
    page = build(pairs, store.open_photo)
    check_size(page)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {out}: {len(pairs)} pairs, {len(page) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
