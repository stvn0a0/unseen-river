"""Everything the final test uses, held still by checksums before it.

scripts/freeze.py writes two files after a fresh rehearsal has passed:

- rules/FREEZE.json: the versions of all software, the pretrained models' files,
  and for each final camera its samples, its entries in the shared data files and
  every original photo.
- rules/FREEZE.txt: this project's code, fitted models and practice results, the
  lock, and FREEZE.json itself.
"""

import hashlib
import json
import math
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np

from unseen_river import environment, finetune, lock, shortcuts, store

FREEZE_FILE = "rules/FREEZE.txt"
STATE_FILE = "rules/FREEZE.json"
FITTED = ("season", "season_near", "brightness", "small_layer")  # water amount has nothing fitted
SIMPLE = "results/practice/simple.json"
DECISION = "results/practice/decision.json"
CHECKS = "results/practice/shortcuts.json"
SNOW_CHECK = "results/practice/snow_check.json"  # may be absent
RULE = "rules/abstain.json"
SITE_FIELDS = dict(lat=(int, float), lon=(int, float), tidal=bool)
SHOWN = 5  # photos named in a message


def fitted_file(root: Path, method: str) -> Path:
    """Where scripts/06d_fit.py saves a fitted method."""
    return root / "data" / "fitted" / f"{method}.npz"


def is_code(name: str) -> bool:
    """True for the files that the fix of a bug may change. The locked ones among them can't change anyway."""
    return name.endswith(".py")


# This project's files

def rehearsed_names(root: Path) -> list[str]:
    """The files that a rehearsal uses as the final test does. Raises ValueError or FileNotFoundError if one that
    names others can't be read."""
    run = root / store.read_object(root / DECISION, "run")["run"]
    found = [run / finetune.RUN_FILE, finetune.saved_weights(run), *(fitted_file(root, name) for name in FITTED),
             store.DATA / shortcuts.snow_text_file().relative_to(store.derived()),
             *(root / name for name in (SIMPLE, DECISION, CHECKS, RULE, lock.LOCK_FILE, "scripts/07_final_test.py")),
             *(root / "src" / "unseen_river").rglob("*.py")]
    if (root / SNOW_CHECK).exists():
        found.append(root / SNOW_CHECK)
    return sorted(path.relative_to(root).as_posix() for path in found)


def names(root: Path) -> list[str]:
    return sorted([*rehearsed_names(root), STATE_FILE])


def used(root: Path) -> dict:
    """What a rehearsal was run with. The freeze is refused unless this is the same as when one passed."""
    return dict(files=lock.parse(lock.listing(root, rehearsed_names(root))), versions=environment.versions(),
                models=environment.model_files())


def check_files(root: Path) -> None:
    """Raise lock.LockBroken unless every file in FREEZE.txt is as it was frozen."""
    if not (root / FREEZE_FILE).exists():
        raise lock.LockBroken(f"{FREEZE_FILE} is missing: run scripts/freeze.py")
    lock.check_listing(root, FREEZE_FILE, names(root))


# The final cameras' data

def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _cameras() -> Iterator[tuple[str, Path, dict]]:
    """Each final camera's id, its sample file and its site's entry. Raises ValueError if a needed field is missing."""
    split = store.read_object(store.SPLIT, "final", "cameras")
    sites = {}
    for entry in store.read_json(store.DATA / "sites.json", []):
        sites[entry.get("site")] = entry
    for cam_id in split["final"]:
        locked = split["cameras"][cam_id]
        entry = sites.get(locked["site"])
        if entry is None:
            raise ValueError(f"data/sites.json has no entry for {cam_id}'s site")
        for field, kind in SITE_FIELDS.items():
            if not isinstance(entry.get(field), kind):
                raise ValueError(f"data/sites.json has no usable {field} for {cam_id}'s site")
        yield cam_id, store.DATA / "samples" / f"{cam_id}.json", entry


def _usable(sample) -> bool:
    """True if the sample has a time, a name and a level that the final test can use."""
    try:
        time, name, level = sample["time"], sample["name"], sample["level"]
        if datetime.fromisoformat(time).tzinfo is not None:
            return False
        np.datetime64(time, "s")  # as store.records() reads it
        return (isinstance(name, str) and name != "" and isinstance(level, int | float)
                and not isinstance(level, bool) and math.isfinite(level))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def check_samples() -> None:
    """Raise ValueError unless every final sample is usable. Says how many are not, and never a value."""
    found = []
    for cam_id, path, _ in _cameras():
        samples = store.read_object(path, "samples")["samples"]
        if not isinstance(samples, list):
            raise ValueError(f"{cam_id}'s samples are not a list")
        useless = sum(not _usable(sample) for sample in samples)
        if useless:
            found.append(f"{useless} of {cam_id}'s {len(samples)} samples have no usable time, name or level")
    if found:
        raise ValueError("; ".join(found))


def camera_data() -> dict[str, dict]:
    """The checksums of each final camera's data. Its content is only hashed, and its photos only checked.

    Raises ValueError if a photo that isn't recorded as bad is missing, broken or blank.
    """
    bad, wanted = store.bad_photos(), store.download_list("final")
    found, useless = {}, []
    for cam_id, samples, site in _cameras():
        photos = {}
        for name in wanted[cam_id]:
            if name in bad.get(cam_id, {}):
                continue
            path = store.photo_path(cam_id, name, masked=False)
            problem = store.photo_problem(path.read_bytes()) if path.exists() else "missing"
            if problem:
                useless.append(f"{cam_id}/{name} ({problem})")
            else:
                photos[name] = lock.checksum(path)
        found[cam_id] = dict(samples=lock.checksum(samples), site=_digest(site), bad=_digest(bad.get(cam_id, {})),
                             photos=photos)
    if useless:
        raise ValueError(f"{len(useless)} final photos are no use and not recorded as bad: "
                         f"{', '.join(useless[:SHOWN])}. Delete the broken files and run scripts/04_photos.py download")
    return found


def state() -> dict:
    """What FREEZE.json holds."""
    check_samples()
    return dict(versions=environment.versions(), models=environment.model_files(), cameras=camera_data())


def photo_is_frozen(cameras: dict, cam_id: str, name: str) -> bool:
    """True if the original photo is the one that FREEZE.json's cameras name."""
    path = store.photo_path(cam_id, name, masked=False)
    return path.exists() and lock.checksum(path) == cameras[cam_id]["photos"].get(name)


def changes(frozen: dict, unreadable: dict[str, dict[str, str]]) -> list[str]:
    """Everything that is no longer as FREEZE.json's content says, in words.

    unreadable holds the photos that the run itself found to be bad, by camera.
    These are allowed among the bad photos, and are not looked at.
    """
    found = environment.differences(frozen["versions"], environment.versions())
    models = environment.model_files()
    found += [f"the model file {name} has changed or gone" for name in sorted(frozen["models"].keys() | models.keys())
              if frozen["models"].get(name) != models.get(name)]
    bad, photos = store.bad_photos(), []
    for cam_id, samples, site in _cameras():
        before, added = frozen["cameras"][cam_id], unreadable.get(cam_id, {})
        others = {name: why for name, why in bad.get(cam_id, {}).items() if added.get(name) != why}
        if not samples.exists() or lock.checksum(samples) != before["samples"]:
            found.append(f"{cam_id}'s samples have changed or gone")
        if _digest(site) != before["site"]:
            found.append(f"{cam_id}'s entry in data/sites.json has changed")
        if _digest(others) != before["bad"]:
            found.append(f"{cam_id}'s bad photos in data/bad_photos.json have changed")
        photos += [f"{cam_id}/{name}" for name in before["photos"]
                   if name not in added and not photo_is_frozen(frozen["cameras"], cam_id, name)]
    if photos:
        found.append(f"{len(photos)} original photos have changed or gone: {', '.join(photos[:SHOWN])}. Restore them: "
                     "delete these files from data/photos/original and run scripts/04_photos.py download")
    return found
