"""Step 14: add the last finished day to the live record.

    python scripts/14_daily.py --record FOLDER --model FOLDER --photos FOLDER [--background DAYS]

--record is a copy of the branch `record`. The job takes each final camera's newest
midday photo of the day and the gauge reading next to it, covers the text on the
photo, and lets the frozen model score it. It writes days/<day>.json and works
out latest.json from all days. It never writes a day twice, and makes up for
missed ones, a week at most. The model, the code that prepares photos for it and
the packages it runs on must be the ones that were frozen before the final test.

A day with fewer than 60 cameras isn't saved while a later run can still try it
again, because an outage would then stay in the record for good. That looks only
at how many cameras answered, never at how the model did.

--background starts a record: it takes that many finished days, which the first
new photos are compared with, and which are never counted themselves.

It needs no graphics card.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import sys
import time
import urllib.error
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

from unseen_river import captions, daily, finetune, game_pairs, lock, small_layer, store, usgs

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ("epoch-6.safetensors", "run.json")
PACKAGES = ("torch", "transformers", "safetensors", "numpy", "pillow", "opencv-python-headless", "onnxruntime", "rapidocr")
FEWEST = 60  # cameras, for a day to be saved while it can still be tried again
AT_ONCE = 4  # photos
LONGEST_WAIT = 900  # seconds to sit out one refusal
GIVE_UP = 90  # seconds to sit out other trouble with one request
SILENT_IN_A_ROW = 5  # after this many, the service is taken to be down
NO_ANSWER, BROKEN = "no answer", "broken photo"
_SPEC = importlib.util.spec_from_file_location("photos_step", Path(__file__).with_name("04_photos.py"))
photos_step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(photos_step)


def _freeze() -> dict:
    return json.loads((ROOT / "rules" / "FREEZE.json").read_bytes())


def frozen_files(model: Path) -> Iterator[tuple[str, Path, str]]:
    """The frozen files that a score depends on: name, where it is on this computer, and frozen checksum.

    These are the trained model, the project's code, the pretrained model it starts from
    (downloaded if it isn't here) and the text detector.
    """
    for name, checksum in lock.parse((ROOT / "rules" / "FREEZE.txt").read_text(encoding="utf-8")).items():
        if name.endswith(MODEL_FILES):
            yield name, model / name.rpartition("/")[2], checksum
        elif name.startswith("src/"):
            yield name, ROOT / name, checksum
    repo, revision = small_layer.BACKBONES["dinov2"]
    packages = Path(importlib.util.find_spec("rapidocr").origin).parents[1]
    for name, checksum in _freeze()["models"].items():
        if name.startswith(f"{repo}/{revision}/"):
            file = name.rpartition("/")[2]
            yield name, Path(hf_hub_download(repo, file, revision=revision, token=False)), checksum
        elif name.startswith("rapidocr/"):
            yield name, packages / name, checksum


def check_versions() -> None:
    """Stop unless the packages that a score depends on have the versions of the final test."""
    frozen = _freeze()["versions"]["packages"]
    for name in PACKAGES:
        # torch says after a + whether it is for a graphics card or a normal processor
        here, then = importlib.metadata.version(name).partition("+")[0], frozen[name].partition("+")[0]
        if here != then:
            sys.exit(f"{name} {here} is installed, but the final test ran with {then}.")


def check_frozen(model: Path) -> None:
    """Stop unless everything that a score depends on is as it was frozen before the final test."""
    for name, path, checksum in frozen_files(model):
        if lock.checksum(path) != checksum:
            sys.exit(f"{name} is not the frozen file: its checksum isn't the one in rules/.")
    check_versions()


def new_client(get=usgs.http_get, sleep=time.sleep) -> usgs.Client:
    """A Client that sits out trouble for a minute and a half, not for the hour that collecting the photos took."""
    usgs.GIVE_UP_WAITED = GIVE_UP  # set from here, because usgs.py is frozen
    return usgs.Client(get, sleep, max_wait=LONGEST_WAIT)


def is_down(outcomes: list[str | None]) -> bool:
    """Whether the last few requests all got no answer."""
    return outcomes[-SILENT_IN_A_ROW:] == [NO_ANSWER] * SILENT_IN_A_ROW


def fetch(client, cam_id: str, name: str) -> str | None:
    """Download a photo and make its covered copy. Returns the reason if there is none, otherwise None."""
    try:
        data = client.download(photos_step.photo_url(cam_id, name))
    except Exception as error:  # one photo's trouble is its own
        print(f"{name}: {error!r}")
        return BROKEN if isinstance(error, urllib.error.HTTPError) and error.code == 404 else NO_ANSWER
    if not store.save_photo(store.photo_path(cam_id, name, masked=False), data):
        return BROKEN
    try:
        captions.cover_photo(cam_id, name)
    except Exception as error:
        print(f"{name}: {error!r}")
        return BROKEN
    return None


class Judge:
    """Scores photos with the frozen model, on a normal processor."""

    def __init__(self, folder: Path, client):
        check_frozen(folder)
        self._model, self._client = finetune.FineTuned(folder, device="cpu"), client

    def __call__(self, wanted: list[tuple[str, str]]) -> dict[tuple[str, str], float | str]:
        """Each photo's score, or the reason it has none."""
        outcomes = []

        def fetched(photo: tuple[str, str]) -> str | None:
            if is_down(outcomes):
                return NO_ANSWER
            reason = fetch(self._client, *photo)
            outcomes.append(reason)
            return reason

        with ThreadPoolExecutor(AT_ONCE) as pool:
            reasons = list(pool.map(fetched, wanted))
        by_camera, scores = {}, {}
        for (cam_id, name), reason in zip(wanted, reasons, strict=True):
            if reason:
                scores[cam_id, name] = reason
            else:
                by_camera.setdefault(cam_id, []).append(name)
        for cam_id, names in by_camera.items():
            cam = store.CameraRecord(cam_id=cam_id, site="", huc4="", lat=0.0, lon=0.0, state="", tidal=False,
                                     times=np.zeros(len(names), dtype="datetime64[s]"), names=names,
                                     levels=np.zeros(len(names)), extra=[])
            scores |= {(cam_id, name): float(score) for name, score in zip(names, self._model.predict(cam), strict=True)}
        return scores


def look(client, cameras: list[dict], days: list[date], now: datetime) -> dict[date, dict]:
    """For each day and camera: (time, name, level), or the reason there is none."""
    start = datetime(days[0].year, days[0].month, days[0].day)  # midday is after midnight UTC of its date at every camera
    names, found, outcomes = {}, {day: {} for day in days}, []
    for camera in cameras:
        if is_down(outcomes):
            print(f"No answer {SILENT_IN_A_ROW} times in a row: the other cameras aren't asked.")
            break
        try:
            names[camera["cam_id"]] = client.photo_names(camera["cam_id"], start, now)
            outcomes.append(None)
        except usgs.RateLimited:
            raise
        except Exception as error:  # one camera's trouble is its own
            print(f"{camera['cam_id']}: {error!r}")
            outcomes.append(NO_ANSWER)
    levels = daily.readings_of(client, {camera["site"]: camera["series_id"] for camera in cameras}, start, now)
    for camera in cameras:
        cam_id = camera["cam_id"]
        for day in days:
            photo = daily.photo_on(day, names.get(cam_id, []), camera["lon"])
            level = photo and daily.level_at(photo[0], levels[camera["site"]])
            found[day][cam_id] = (NO_ANSWER if cam_id not in names else "no photo" if photo is None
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
        background: int | None = None, fewest: int = FEWEST) -> list[date]:
    """Record the finished days that are missing, and work out latest.json. Returns the new days.

    A day with fewer than `fewest` shots waits for the next run, and so do the days after
    it, unless it is the oldest that a run makes up for. Then it is recorded as it is.
    """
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
    scores, new = judge(photos), []
    for day in days:
        shots, missing = {}, {}
        for cam_id, seen in found[day].items():
            if isinstance(seen, str):
                missing[cam_id] = seen
            elif isinstance(scores[cam_id, seen[1]], str):
                missing[cam_id] = scores[cam_id, seen[1]]
            else:
                taken, name, level = seen
                shots[cam_id] = dict(time=taken.isoformat(), name=name, level=level, score=round(scores[cam_id, name], 4),
                                     season=season[cam_id][day.timetuple().tm_yday - 1])
        if background is None and len(shots) < fewest and (newest - day).days < daily.CATCH_UP - 1:
            waits = (f"Only {len(shots)} of the {len(cameras)} cameras can be scored for {day:%B} {day.day}, {day.year}. "
                     "It isn't saved, and the next run tries again.")
            if not new:
                sys.exit(waits)
            print(f"::warning::{waits}")
            break
        save_day(folder, dict(day=f"{day}", background=background is not None, shots=shots, missing=missing))
        new.append(day)
    if state := daily.summary(saved_days(folder)):
        (folder / "latest.json").write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8", newline="\n")
    return new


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
    client = new_client()
    game_pairs.open_final_cameras()
    judge = Judge(given.model, client)
    store.DATA = given.photos
    days = run(given.record, client, cameras, season, judge, given.now, given.background)
    print(f"New days: {', '.join(map(str, days)) or 'none'}. {client.requests} requests.")
    if (given.record / "latest.json").exists():
        print((given.record / "latest.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
