"""Step 5: pages of covered training photos, to check by eye that no date or
temperature can still be read.

    python scripts/caption_sheet.py
    python scripts/caption_sheet.py --seed 2028
    python scripts/caption_sheet.py --seed 2029 --new-cameras

Takes 100 random downloaded training photos (the same ones for the same seed),
covers their writing with the current settings in captions.py and writes to
data/sheets:

    captions_<seed>_<n>.jpg    the whole photos, 20 a page
    strips_<seed>_<n>.jpg      the top and bottom of each at twice the size, where
                               the smallest writing is, 8 photos a page

It saves no masked photos.

The settings were tuned on the draws of TUNED_ON, so only another seed is a fair
check. If one fails and a setting is changed, take a new one. --new-cameras leaves
out every camera that is in those draws.
"""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from unseen_river import captions, store

TUNED_ON = (2026, 2027)
SEED = 2026
COUNT = 100
COLUMNS, ROWS = 4, 5
WIDTH, HEIGHT, LABEL = 720, 540, 24
STRIP, LARGER, STRIPS_PER_PAGE = 0.09, 2, 8  # the strip's height as a share of the photo's width


def pick(count: int = COUNT, seed: int = SEED, new_cameras: bool = False) -> list[tuple[str, str]]:
    """(camera, name) of random downloaded training photos."""
    bad = store.read_json(store.DATA / "bad_photos.json", {})
    photos = [(cam_id, name)
              for cam_id, names in store.download_list("train").items() for name in names
              if name not in bad.get(cam_id, {}) and store.photo_path(cam_id, name, masked=False).exists()]
    if new_cameras:
        seen = {cam_id for tuned in TUNED_ON for cam_id, _ in pick(COUNT, tuned)}
        photos = [photo for photo in photos if photo[0] not in seen]
    return random.Random(seed).sample(photos, min(count, len(photos)))


def covered_photo(cam_id: str, name: str) -> Image.Image:
    image = store.open_photo(cam_id, name)
    return captions.cover_text(image, captions.find_text(image))


def save(page: Image.Image, name: str) -> Path:
    path = store.DATA / "sheets" / name
    store.write_atomically(path, lambda file: page.save(file, "JPEG", quality=95))
    return path


def draw(picked: list[tuple[str, str]], seed: int = SEED) -> list[Path]:
    """Write the pages of whole photos, numbered from 1. Returns their paths."""
    font = ImageFont.load_default(14)
    pages = []
    for first in range(0, len(picked), COLUMNS * ROWS):
        covered = []
        for cam_id, name in picked[first:first + COLUMNS * ROWS]:
            image = covered_photo(cam_id, name)
            image.thumbnail((WIDTH, HEIGHT))
            covered.append((name, image))
        row_height = max(image.height for _, image in covered) + LABEL
        page = Image.new("RGB", (COLUMNS * WIDTH, ((len(covered) - 1) // COLUMNS + 1) * row_height), "white")
        for place, (name, image) in enumerate(covered):
            x, y = place % COLUMNS * WIDTH, place // COLUMNS * row_height
            page.paste(image, (x, y))
            ImageDraw.Draw(page).text((x + 4, y + row_height - LABEL + 4),
                                      f"{first + place + 1}  {name}", fill="black", font=font)
        pages.append(save(page, f"captions_{seed}_{len(pages) + 1}.jpg"))
    return pages


def draw_strips(picked: list[tuple[str, str]], seed: int = SEED) -> list[Path]:
    """Write the pages of enlarged strips, with the same numbers. Returns their paths."""
    font = ImageFont.load_default(14)
    width, height = LARGER * WIDTH, round(LARGER * WIDTH * STRIP)
    pages = []
    for first in range(0, len(picked), STRIPS_PER_PAGE):
        some = picked[first:first + STRIPS_PER_PAGE]
        page = Image.new("RGB", (width, len(some) * (2 * height + LABEL)), "white")
        for place, (cam_id, name) in enumerate(some):
            image, y = covered_photo(cam_id, name), place * (2 * height + LABEL)
            strip = min(round(STRIP * image.width), image.height)
            for number, top in enumerate((0, image.height - strip)):
                part = image.crop((0, top, image.width, top + strip))
                page.paste(part.resize((width, height), Image.Resampling.BICUBIC), (0, y + number * height))
            ImageDraw.Draw(page).text((4, y + 2 * height + 4), f"{first + place + 1}  {name}", fill="black", font=font)
        pages.append(save(page, f"strips_{seed}_{len(pages) + 1}.jpg"))
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Pages of covered training photos, to check by eye.")
    parser.add_argument("--seed", type=int, default=SEED, help="another number takes other photos")
    parser.add_argument("--new-cameras", action="store_true", help="only cameras the settings weren't tuned on")
    args = parser.parse_args()
    picked = pick(COUNT, args.seed, args.new_cameras)
    print(f"{len(picked)} photos, cover version {captions.COVER_VERSION}.")
    for path in draw(picked, args.seed) + draw_strips(picked, args.seed):
        print(path)


if __name__ == "__main__":
    main()
