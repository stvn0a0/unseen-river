"""Step 5: pages of covered training photos, to check by eye that no date or
temperature can still be read.

Takes 100 random downloaded training photos (the same ones on every run), covers
their writing with the current settings in captions.py and writes
data/sheets/captions_<n>.jpg. It saves no masked photos.
"""

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from unseen_river import captions, store

SEED = 2026
COUNT = 100
COLUMNS, ROWS = 4, 5
WIDTH, HEIGHT, LABEL = 720, 540, 24


def pick(count: int = COUNT) -> list[tuple[str, str]]:
    """(camera, name) of random downloaded training photos."""
    bad = store.read_json(store.DATA / "bad_photos.json", {})
    photos = [(cam_id, name)
              for cam_id, names in store.download_list("train").items() for name in names
              if name not in bad.get(cam_id, {}) and store.photo_path(cam_id, name, masked=False).exists()]
    return random.Random(SEED).sample(photos, min(count, len(photos)))


def draw(picked: list[tuple[str, str]]) -> list[Path]:
    """Write the pages, photos numbered from 1. Returns their paths."""
    font = ImageFont.load_default(14)
    pages = []
    for first in range(0, len(picked), COLUMNS * ROWS):
        covered = []
        for cam_id, name in picked[first:first + COLUMNS * ROWS]:
            image = store.open_photo(cam_id, name)
            image = captions.cover_text(image, captions.find_text(image))
            image.thumbnail((WIDTH, HEIGHT))
            covered.append((name, image))
        row_height = max(image.height for _, image in covered) + LABEL
        page = Image.new("RGB", (COLUMNS * WIDTH, ((len(covered) - 1) // COLUMNS + 1) * row_height), "white")
        for place, (name, image) in enumerate(covered):
            x, y = place % COLUMNS * WIDTH, place // COLUMNS * row_height
            page.paste(image, (x, y))
            ImageDraw.Draw(page).text((x + 4, y + row_height - LABEL + 4),
                                      f"{first + place + 1}  {name}", fill="black", font=font)
        path = store.DATA / "sheets" / f"captions_{len(pages) + 1}.jpg"
        store.write_atomically(path, lambda file: page.save(file, "JPEG", quality=95))
        pages.append(path)
    return pages


def main() -> None:
    picked = pick()
    print(f"{len(picked)} photos, detector settings {captions.THRESHOLD} and {captions.BOX_THRESHOLD}.")
    for path in draw(picked):
        print(path)


if __name__ == "__main__":
    main()
