"""Step 14: add the last finished day to the live record.

    python scripts/14_daily.py --record FOLDER --model FOLDER [--background DAYS]

FOLDER is a copy of the branch `record`. The job takes each final camera's newest
midday photo of the day and the gauge reading next to it, covers the text on the
photo, and lets the frozen model score it. It writes days/<day>.json and works
out latest.json from all days. It never writes a day twice, and makes up for
missed ones, a week at most. The model must have the checksums of rules/FREEZE.txt.

--background starts a record: it takes that many finished days, which the first
new photos are compared with, and which are never counted themselves.

It needs no graphics card.
"""

import argparse
import importlib.util
import json
import sys
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np

from unseen_river import captions, daily, finetune, game_pairs, lock, store, usgs

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ("epoch-6.safetensors", "run.json")
AT_ONCE = 4  # photos
LONGEST_WAIT = 900  # seconds to sit out one refusal
_SPEC = importlib.util.spec_from_file_location("photos_step", Path(__file__).with_name("04_photos.py"))
photos_step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(photos_step)


def check_model(folder: Path) -> None:
    """Stop unless this is the model that was frozen before the final test."""
    frozen = {name.rpartition("/")[2]: (checksum, name) for checksum, name in (
        line.split(maxsplit=1) for line in (ROOT / "rules" / "FREEZE.txt").read_text(encoding="utf-8").splitlines()
        if line.endswith(MODEL_FILES))}
    for name in MODEL_FILES:
        if lock.checksum(folder / name) != frozen[name][0]:
            sys.exit(f"{folder / name} is not the frozen model's file: its checksum isn't the one in rules/FREEZE.txt.")


def fetch(client, cam_id: str, name: str) -> bool:
    """Download a photo and make its covered copy. False if it is gone, broken or blank."""
    try:
        data = client.download(photos_step.photo_url(cam_id, name))
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            return False
        raise
    if not store.save_photo(store.photo_path(cam_id, name, masked=False), data):
        return False
    captions.cover_photo(cam_id, name)
    return True


class Judge:
    """Scores photos with the frozen model, on a normal processor."""

    def __init__(self, folder: Path, client):
        check_model(folder)
        self._model, self._client = finetune.FineTuned(folder, device="cpu"), client

    def __call__(self, wanted: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
        with ThreadPoolExecutor(AT_ONCE) as pool:
            there = list(pool.map(lambda photo: fetch(self._client, *photo), wanted))
        by_camera, scores = {}, {}
        for (cam_id, name), fetched in zip(wanted, there, strict=True):
            if fetched:
                by_camera.setdefault(cam_id, []).append(name)
        for cam_id, names in by_camera.items():
            cam = store.CameraRecord(cam_id=cam_id, site="", huc4="", lat=0.0, lon=0.0, state="", tidal=False,
                                     times=np.zeros(len(names), dtype="datetime64[s]"), names=names,
                                     levels=np.zeros(len(names)), extra=[])
            scores |= {(cam_id, name): float(score) for name, score in zip(names, self._model.predict(cam), strict=True)}
        return scores


def look(client, cameras: list[dict], days: list[date], now: datetime) -> dict[date, dict]:
    """For each day and camera: (time, name, level), or the reason there is none."""
    start = datetime.combine(days[0], time())  # midday is after midnight UTC of its date at every camera
    names, found = {}, {day: {} for day in days}
    for camera in cameras:
        try:
            names[camera["cam_id"]] = client.photo_names(camera["cam_id"], start, now)
        except usgs.RateLimited:
            raise
        except Exception as error:  # one camera's trouble is its own
            print(f"{camera['cam_id']}: {error!r}")
    levels = daily.readings_of(client, {camera["site"]: camera["series_id"] for camera in cameras}, start, now)
    for camera in cameras:
        cam_id = camera["cam_id"]
        for day in days:
            photo = daily.photo_on(day, names.get(cam_id, []), camera["lon"])
            level = photo and daily.level_at(photo[0], levels[camera["site"]])
            found[day][cam_id] = ("no answer" if cam_id not in names else "no photo" if photo is None
                                  else "no reading" if level is None else (*photo, level))
    return found


def save_day(folder: Path, record: dict) -> None:
    """Write a day once. Raises FileExistsError if it is there."""
    path = folder / "days" / f"{record['day']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(text)


def saved_days(folder: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((folder / "days").glob("*.json"))]


def run(folder: Path, client, cameras: list[dict], season: dict, judge, now: datetime,
        background: int | None = None) -> list[date]:
    """Record the finished days that are missing, and work out latest.json. Returns the new days."""
    newest = min(daily.finished_day(camera["lon"], now) for camera in cameras)  # finished at every camera
    earlier = saved_days(folder)
    if background is not None:
        if earlier:
            sys.exit("This record has begun, so it takes no background.")
        days = [newest - timedelta(days=back) for back in range(background - 1, -1, -1)]
    elif not earlier:
        sys.exit("This record has no days to compare with: start it with --background.")
    else:
        days = daily.days_to_do(date.fromisoformat(earlier[-1]["day"]), newest)
    if not days:
        return []
    found = look(client, cameras, days, now)
    photos = [(cam_id, seen[1]) for seen_by in found.values() for cam_id, seen in seen_by.items() if not isinstance(seen, str)]
    scores = judge(photos)
    for day in days:
        shots, missing = {}, {}
        for cam_id, seen in found[day].items():
            if isinstance(seen, str):
                missing[cam_id] = seen
            elif (cam_id, seen[1]) not in scores:
                missing[cam_id] = "broken photo"
            else:
                taken, name, level = seen
                shots[cam_id] = dict(time=taken.isoformat(), name=name, level=level, score=round(scores[cam_id, name], 4),
                                     season=season[cam_id][day.timetuple().tm_yday - 1])
        save_day(folder, dict(day=f"{day}", background=background is not None, shots=shots, missing=missing))
    if state := daily.summary(saved_days(folder)):
        (folder / "latest.json").write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8", newline="\n")
    return days


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Add the last finished day to the live record.")
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True, help="a folder for the photos, which can be thrown away")
    parser.add_argument("--background", type=int)
    parser.add_argument("--now", type=datetime.fromisoformat, default=datetime.now(UTC).replace(tzinfo=None))
    given = parser.parse_args(argv)
    cameras, season = (json.loads((ROOT / "record" / name).read_text(encoding="utf-8"))
                       for name in ("cameras.json", "season.json"))
    client = usgs.Client(max_wait=LONGEST_WAIT)
    game_pairs.open_final_cameras()
    judge = Judge(given.model, client)
    store.DATA = given.photos
    days = run(given.record, client, cameras, season, judge, given.now, given.background)
    print(f"New days: {', '.join(map(str, days)) or 'none'}. {client.requests} requests.")
    if (given.record / "latest.json").exists():
        print((given.record / "latest.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
