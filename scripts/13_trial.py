"""Step 13: can GitHub's machines look up a day's photos and gauge readings?

    python scripts/13_trial.py [--now 2026-12-28T19:30]

A trial for the live record. It asks for every final camera's photo of the day
and the gauge reading next to it, and prints one line. It downloads no photo,
runs no model and saves nothing. It needs only Python.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unseen_river import daily, usgs  # noqa: E402

CAMERAS = ROOT / "record" / "cameras.json"
NEEDED = 90  # cameras with a photo and a reading
LONGEST_WAIT = 300  # seconds to sit out one refusal


def look(client: usgs.Client, cameras: list[dict], now: datetime) -> dict:
    """How many cameras have a photo of the day, and how many of those a reading."""
    photos, trouble = {}, 0
    for camera in cameras:
        try:
            names = client.photo_names(camera["cam_id"], now - timedelta(hours=12), now)
        except usgs.RateLimited:
            raise
        except Exception as error:  # one camera's trouble is counted, and the others go on
            print(f"{camera['cam_id']}: {error!r}")
            trouble += 1
            continue
        if photo := daily.photo_of_the_day(names, camera["lon"], now):
            photos[camera["site"]] = photo[0]
    levels = daily.readings_of(client, {camera["site"]: camera["series_id"] for camera in cameras},
                               now - timedelta(hours=12), now + daily.NEAREST)
    both = sum(daily.level_at(time, levels[site]) is not None for site, time in photos.items())
    return dict(cameras=len(cameras), photos=len(photos), both=both, trouble=trouble)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Look up a day's photos and readings, and save nothing.")
    parser.add_argument("--now", type=datetime.fromisoformat, default=datetime.now(UTC).replace(tzinfo=None))
    now = parser.parse_args(argv).now
    client, began = usgs.Client(max_wait=LONGEST_WAIT), time.time()
    try:
        found = look(client, json.loads(CAMERAS.read_text(encoding="utf-8")), now)
    except usgs.RateLimited as refused:
        sys.exit(f"TRIAL {now:%Y-%m-%d %H:%M} UTC: NOT passed, {refused} after {client.requests} requests")
    passed = found["both"] >= NEEDED
    print(f"TRIAL {now:%Y-%m-%d %H:%M} UTC: {'passed' if passed else 'NOT passed'}. {found['cameras']} cameras, "
          f"{found['photos']} with a photo, {found['both']} with a photo and a reading, {found['trouble']} with trouble, "
          f"{client.requests} requests, {(time.time() - began) / 60:.1f} minutes")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
