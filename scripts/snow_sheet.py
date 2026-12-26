"""Step 6a: pages of photos for checking the snow flag by eye.

Picks 100 photos, 50 flagged as snowy or icy and 50 not, each half with at most
2 from one camera, and writes them, covered and in mixed order, to
data/sheets/snow_<group>_<draw>_<page>.jpg. The sheets don't say which photos
are flagged. That is in snow_<group>_<draw>_key.csv: open it only after writing
down, for every number, whether you see snow or ice. Then put the result of the
last practice draw in results/practice/snow_check.json, for shortcuts.md:

    {"right": 93, "shown": 100, "threshold": 0.0}

    .venv/Scripts/python.exe scripts/snow_sheet.py                    100 practice photos
    .venv/Scripts/python.exe scripts/snow_sheet.py --group train      training photos, to adjust the threshold on
    .venv/Scripts/python.exe scripts/snow_sheet.py --draw 2           practice photos for a recheck, all new ones

The choice is the same on every run. It needs the photos' features, so the
graphics card must have 12 GB free for any that aren't in data/cache.
"""

import argparse
import collections
import csv
import importlib.util
import io
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from unseen_river import shortcuts, store

_SPEC = importlib.util.spec_from_file_location("simple_step", Path(__file__).with_name("05_practice.py"))
simple_step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(simple_step)

SEED = 2026
EACH = 50  # flagged photos, and as many that aren't
PER_CAMERA = 2  # in each half, so a camera with flagged photos can also show its unflagged ones
COLUMNS, ROWS = 4, 5
WIDTH, HEIGHT, LABEL = 720, 540, 24


def pick(cams: list, leads: dict, group: str, draw: int, exclude: set = frozenset()) -> list[dict]:
    """Up to EACH flagged and EACH other photos, in mixed order, numbered from 1.

    leads[cam_id] is shortcuts.snow_lead of that camera. exclude holds the
    (cam_id, name) of photos not to pick.
    """
    threshold = shortcuts.SNOW_THRESHOLD
    photos = [dict(cam_id=cam.cam_id, name=name, lead=float(lead), flagged=bool(lead > threshold))
              for cam in sorted(cams, key=lambda cam: cam.cam_id)
              for name, lead in zip(cam.names, leads[cam.cam_id])
              if (cam.cam_id, name) not in exclude]
    rng = random.Random(f"{SEED} {group} {draw}")
    rng.shuffle(photos)
    picked = []
    for flagged in (True, False):
        count, of_camera = 0, collections.Counter()
        for photo in photos:
            if count < EACH and photo["flagged"] == flagged and of_camera[photo["cam_id"]] < PER_CAMERA:
                picked.append(photo)
                of_camera[photo["cam_id"]] += 1
                count += 1
    rng.shuffle(picked)
    return [dict(number=number, **photo) for number, photo in enumerate(picked, 1)]


def draw_pages(picked: list[dict], stem: str) -> list[Path]:
    """Write the pages, showing each covered photo with its number only."""
    font = ImageFont.load_default(18)
    pages = []
    for first in range(0, len(picked), COLUMNS * ROWS):
        shown = []
        for photo in picked[first:first + COLUMNS * ROWS]:
            image = store.open_photo(photo["cam_id"], photo["name"], masked=True)
            image.thumbnail((WIDTH, HEIGHT))
            shown.append((photo["number"], image))
        row_height = max(image.height for _, image in shown) + LABEL
        page = Image.new("RGB", (COLUMNS * WIDTH, ((len(shown) - 1) // COLUMNS + 1) * row_height), "white")
        for place, (number, image) in enumerate(shown):
            x, y = place % COLUMNS * WIDTH, place // COLUMNS * row_height
            page.paste(image, (x, y))
            ImageDraw.Draw(page).text((x + 4, y + row_height - LABEL + 2), str(number), fill="black", font=font)
        path = store.DATA / "sheets" / f"{stem}_{len(pages) + 1}.jpg"
        store.write_atomically(path, lambda file: page.save(file, "JPEG", quality=95))
        pages.append(path)
    return pages


def key_path(group: str, draw: int) -> Path:
    return store.DATA / "sheets" / f"snow_{group}_{draw}_key.csv"


def earlier_photos(group: str, draw: int) -> set:
    """The (cam_id, name) of every photo in this group's draws before this one."""
    seen = set()
    for number in range(1, draw):
        path = key_path(group, number)
        if not path.exists():
            sys.exit(f"{path} is missing: make draw {number} first.")
        with open(path, newline="", encoding="utf-8") as file:
            seen |= {(row["cam_id"], row["name"]) for row in csv.DictReader(file)}
    return seen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make pages for checking the snow flag by eye.")
    parser.add_argument("--group", choices=("practice", "train"), default="practice")
    parser.add_argument("--draw", type=int, default=1, help="2 or more repeats no photo of the draws before it")
    args = parser.parse_args(argv)

    exclude = earlier_photos(args.group, args.draw)
    train, practice = simple_step.load()
    cams = practice if args.group == "practice" else train
    leads = {cam.cam_id: shortcuts.snow_lead(cam) for cam in cams}
    picked = pick(cams, leads, args.group, args.draw, exclude)

    text = io.StringIO()
    writer = csv.DictWriter(text, ["number", "cam_id", "name", "lead", "flagged"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(picked)
    key, content = key_path(args.group, args.draw), text.getvalue().encode()
    if key.exists() and key.read_bytes() != content:
        sys.exit(f"{key} holds a different choice, perhaps one already checked. For a recheck on new photos "
                 "use --draw 2 (or the next number); to start this draw over, delete that file.")

    for path in draw_pages(picked, f"snow_{args.group}_{args.draw}"):
        print(path)
    store.write_atomically(key, lambda file: file.write(content))
    flagged = sum(photo["flagged"] for photo in picked)
    if flagged < EACH:
        print(f"There are only {flagged} flagged photos to show, with at most {PER_CAMERA} from a camera.")
    print(f"{len(picked)} photos, threshold {shortcuts.SNOW_THRESHOLD:g}. The key is {key}: don't open it "
          f"before every number is judged.\nThe flag passes if it is right about at least "
          f"{math.ceil(shortcuts.PASS_SHARE * len(picked))} of the {len(picked)}."
          "\nFor a practice draw, then write results/practice/snow_check.json: "
          f'{{"right": N, "shown": {len(picked)}, "threshold": {shortcuts.SNOW_THRESHOLD:g}}}')


if __name__ == "__main__":
    main()
