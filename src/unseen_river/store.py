"""The project's files, the camera records and the final-test guard.

records() is the way to read a camera's photos with their levels, and
open_photo() the way to look at a saved photo. Both refuse the final-test
cameras until unlock_final() has been called.
"""

import contextlib
import functools
import io
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from unseen_river.sampling import Sample

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SPLIT = ROOT / "rules" / "split.json"
GROUPS = ("train", "practice", "final", "dropped")
# A photo is blank if at least BLANK_SHARE of its pixels are within BLANK_WITHIN
# (of 255) of its median color in red, green and blue. In 20 real photos, dark
# ones among them, the share was at most 0.12.
BLANK_WITHIN = 8
BLANK_SHARE = 0.95
MADE_UP = "made-up-"  # how the ids of a rehearsal's made-up cameras begin

_final_unlocked = False
_derived = None  # see derived()


class FinalTestLocked(Exception):
    """The final-test levels were asked for before the final test."""


@dataclass
class CameraRecord:
    """One camera. times (UTC), names and levels run in step, oldest first.

    extra holds more photos from the highest and lowest water. It is filled for
    training cameras only.
    """

    cam_id: str
    site: str
    huc4: str
    lat: float
    lon: float
    state: str
    tidal: bool
    times: np.ndarray
    names: list[str]
    levels: np.ndarray
    extra: list[Sample]


def write_atomically(path: Path, write) -> None:
    """Fill a temporary file with write(file), put it on the disk, then rename it over path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as file:
        write(file)
        file.flush()
        os.fsync(file.fileno())  # or a crash could leave the new name on an empty file
    os.replace(part, path)


def write_json(path: Path, value) -> None:
    """Write value with sorted keys, so the same value always gives the same bytes."""
    text = json.dumps(value, indent=1, sort_keys=True)
    write_atomically(path, lambda file: file.write(text.encode()))


def read_json(path: Path, default):
    """The file's content, or default if there is no file."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_bytes())  # in one go: Windows can't replace a file that is open elsewhere
    except ValueError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error


def read_object(path: Path, *keys: str) -> dict:
    """The file's content, which has to be an object with at least these keys. Raises ValueError if it isn't."""
    content = read_json(path, None)
    if content is None:
        raise FileNotFoundError(2, "is missing", str(path))
    missing = [key for key in keys if key not in content] if isinstance(content, dict) else keys
    if missing or not isinstance(content, dict):
        raise ValueError(f"{path} must hold an object with {', '.join(missing) or 'keys'}")
    return content


def without_nan(value):
    """The same value with None for every NaN, which plain JSON can't hold."""
    if isinstance(value, dict):
        return {key: without_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_nan(item) for item in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def unlock_final() -> None:
    """Let this process read the final-test levels. Only for the final-test script."""
    global _final_unlocked
    _final_unlocked = True


def check_unlocked(group: str) -> None:
    """Raise FinalTestLocked if the group's levels may not be read yet."""
    if group == "final" and not _final_unlocked:
        raise FinalTestLocked("the final-test cameras are read once, by the final-test script")


def derived() -> Path:
    """The folder of all that is made from the photos: covered copies and the cache. Normally data/."""
    return _derived or DATA


@contextlib.contextmanager
def derived_in(folder: Path):
    """Keep covered copies, the cache and made-up cameras in this folder for a while, leaving data/'s alone."""
    global _derived
    before, _derived = _derived, folder
    try:
        yield
    finally:
        _derived = before


def photo_path(cam_id: str, name: str, masked: bool) -> Path:
    """Where a photo is kept: as downloaded, or with its text covered."""
    root = derived() if masked or cam_id.startswith(MADE_UP) else DATA
    return root / "photos" / ("masked" if masked else "original") / cam_id / name


def photo_problem(data: bytes) -> str | None:
    """"broken" or "blank" if these bytes are no use as a photo, otherwise None."""
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return "broken"
    median = np.median(pixels.reshape(-1, 3), axis=0)
    near = (np.abs(pixels - median) <= BLANK_WITHIN).all(axis=2)
    return "blank" if near.mean() >= BLANK_SHARE else None


def save_photo(path: Path, data: bytes) -> bool:
    """Save the photo at path, unless it is broken or blank. True if saved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    if photo_problem(data):
        part.unlink()
        return False
    os.replace(part, path)
    return True


def bad_photos() -> dict[str, dict[str, str]]:
    """For each camera, the photos that are no use and why."""
    return read_json(DATA / "bad_photos.json", {})


def record_bad(bad: dict, photos: list[tuple[str, str, str]]) -> None:
    """Add (camera, name, reason) entries to bad, which bad_photos() gave, and save it."""
    for cam_id, name, reason in photos:
        bad.setdefault(cam_id, {})[name] = reason
    if photos:
        write_json(DATA / "bad_photos.json", bad)


# Every photo that is opened asks for its camera's group. The file is still read each
# time, so a changed split counts at once: only the same bytes aren't worked through again.
_parsed_split = functools.lru_cache(maxsize=1)(json.loads)


def group_of(cam_id: str) -> str:
    split = _parsed_split(SPLIT.read_bytes())
    for group in GROUPS:
        if cam_id in split[group]:
            return group
    if cam_id.startswith(MADE_UP):
        return "made up"
    raise ValueError(f"camera {cam_id!r} is in no group")


def check_camera(cam_id: str) -> None:
    """Raise FinalTestLocked if nothing of this camera's photos may be read yet."""
    check_unlocked(group_of(cam_id))


def open_photo(cam_id: str, name: str, masked: bool = False) -> Image.Image:
    """A saved photo as an RGB image. Raises FinalTestLocked for a final-test camera."""
    check_camera(cam_id)
    with Image.open(photo_path(cam_id, name, masked)) as image:
        return image.convert("RGB")


def _samples(cam_id: str) -> dict:
    return read_object(DATA / "samples" / f"{cam_id}.json", "samples")


def records(group: str) -> list[CameraRecord]:
    """The cameras of "train", "practice" or "final", in camera id order.

    Photos listed in data/bad_photos.json are left out, so that every method
    scores the same ones.
    """
    if group not in ("train", "practice", "final"):
        raise ValueError(f"no records for group {group!r}")
    check_unlocked(group)
    split = json.loads(SPLIT.read_bytes())
    sites = {record["site"]: record for record in json.loads((DATA / "sites.json").read_bytes())}
    bad = bad_photos()
    cameras = []
    for cam_id in split[group]:
        locked = split["cameras"][cam_id]
        record, saved = sites[locked["site"]], _samples(cam_id)
        unusable = bad.get(cam_id, {})
        samples = [s for s in saved["samples"] if s["name"] not in unusable]
        extra = [s for s in saved["extremes"] if s["name"] not in unusable] if group == "train" else []
        cameras.append(CameraRecord(
            cam_id=cam_id, site=locked["site"], huc4=locked["huc4"], lat=record["lat"], lon=record["lon"],
            state=locked["state"], tidal=record["tidal"],
            times=np.array([s["time"] for s in samples], dtype="datetime64[s]"),
            names=[s["name"] for s in samples],
            levels=np.array([s["level"] for s in samples], dtype=float),
            extra=[Sample(datetime.fromisoformat(s["time"]), s["name"], s["level"]) for s in extra]))
    return cameras


def download_list(group: str) -> dict[str, list[str]]:
    """Photo names to fetch for each camera of any group, and never a level.

    Training cameras' names include those of their extremes. Names are sorted.
    """
    if group not in GROUPS:
        raise ValueError(f"no group {group!r}")
    wanted = {}
    for cam_id in json.loads(SPLIT.read_bytes())[group]:
        saved = _samples(cam_id)
        photos = saved["samples"] + (saved["extremes"] if group == "train" else [])
        wanted[cam_id] = sorted(photo["name"] for photo in photos)
    return wanted
