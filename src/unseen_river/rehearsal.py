"""What a rehearsal adds to final.run: made-up odd photos, and the comparison with the practice steps."""

import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from unseen_river import captions, final, finetune, freeze, report, shortcuts, store

USED, PASSED = "USED.json", "PASSED.json"  # freeze.used() of a fresh rehearsal: when it began, and once it passed
TOLERANCE = 1e-9
SHOWN = 20  # single differences in a message


def folder(fresh: bool) -> Path:
    return store.DATA / "rehearsal" / ("fresh" if fresh else "quick")


# Made-up odd photos

def odd_cameras(write: bool = True) -> list[store.CameraRecord]:
    """Three made-up cameras: one with odd photos, one with a single photo and one with none."""
    random = np.random.default_rng(0)

    def noise(width: int, height: int) -> Image.Image:
        return Image.fromarray(random.integers(0, 256, (height, width, 3), dtype=np.uint8))

    photos = {
        "odd": {"gray.jpg": Image.new("RGB", (720, 405), captions.GRAY), "tiny.jpg": noise(8, 6),
                "wide.jpg": noise(1440, 8), "noise.jpg": noise(720, 405)},
        "one": {"only.jpg": noise(720, 405)},
        "none": {},
    }
    cams = []
    for name, images in photos.items():
        cam_id = store.MADE_UP + name
        for file_name, image in images.items() if write else ():
            path = store.photo_path(cam_id, file_name, masked=False)
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, "JPEG")
        days = [datetime.datetime(2026, 1, 1, 18) + datetime.timedelta(days=n) for n in range(len(images))]
        cams.append(store.CameraRecord(
            cam_id=cam_id, site=cam_id, huc4="0000", lat=40.0, lon=-90.0, state="NY", tidal=False,
            times=np.array(days, dtype="datetime64[s]"), names=list(images),
            levels=np.arange(len(images), dtype=float), extra=[]))
    return cams


def try_odd_photos(frozen: final.Frozen, say) -> None:
    """Take the made-up cameras through every model. Raises whatever goes wrong."""
    cams = odd_cameras()
    captions.cover_cameras({cam.cam_id: cam.names for cam in cams}, say)
    for method in frozen.methods.values():
        final.predict(method, cams)
    report.evaluate_own_camera(cams, frozen.simple["settings"])
    shortcuts.check_cameras(frozen.methods[frozen.decision["ships"]], cams)


# The comparison

def covered_differently() -> list[str]:
    """The practice photos whose fresh covered copy isn't byte for byte the one in data/photos/masked."""
    bad = store.bad_photos()
    different = []
    for cam_id, names in store.download_list("practice").items():
        for name in names:
            if name not in bad.get(cam_id, {}):
                fresh = store.photo_path(cam_id, name, masked=True)
                usual = store.DATA / fresh.relative_to(store.derived())
                if not usual.exists() or usual.read_bytes() != fresh.read_bytes():
                    different.append(f"{cam_id}/{name}")
    return different


class _Comparison:
    """Collects, for each method, the numbers that differ."""

    def __init__(self):
        self.found: dict[str, list[tuple[str, float | None, float | None]]] = {}

    def number(self, method: str, what: str, now: float | None, before: float | None) -> None:
        same = now is before if now is None or before is None else abs(now - before) <= TOLERANCE
        if not same:
            self.found.setdefault(method, []).append((what, now, before))

    def scores(self, prefix: str, now: list[dict], before: list[dict]) -> None:
        """Two lists of report's rows, matched by camera and method."""
        now, before = ({(row["cam_id"], row["method"]): row for row in rows} for rows in (now, before))
        for cam_id, method in sorted(now.keys() | before.keys()):
            pair = [rows.get((cam_id, method), {}) for rows in (now, before)]
            if not all(pair):
                self.found.setdefault(prefix + method, []).append((f"{cam_id} is in only one of the two", None, None))
                continue
            for column in final.COLUMNS:
                self.number(prefix + method, f"{cam_id}, {column}", *(row[column] for row in pair))

    def text(self) -> list[str]:
        """One line for each method with the largest difference, then the single differences."""
        lines, single = [], []
        for method, found in self.found.items():
            sizes = [abs(now - before) for _, now, before in found if now is not None and before is not None]
            lines.append(f"{method}: {len(found)} number{' differs' if len(found) == 1 else 's differ'}"
                         + (f", by up to {max(sizes):.2g}" if sizes else ", with nothing to compare on one side"))
            single += [f"  {method}, {what}: {now} now, {before} in practice" for what, now, before in found]
        return lines + single[:SHOWN] + ([f"  and {len(single) - SHOWN} more"] if len(single) > SHOWN else [])


def practice_results(frozen: final.Frozen) -> tuple[dict, dict]:
    """The fine-tuned run's practice scores and the shortcut tables. Raises FileNotFoundError or ValueError."""
    return (store.read_object(store.ROOT / frozen.decision["run"] / finetune.SCORES_FILE, "scores"),
            store.read_object(store.ROOT / freeze.CHECKS, "scores", "tags"))


def differences(details: dict, frozen: final.Frozen) -> list[str]:
    """Every number of a rehearsal that isn't the one the practice steps found, in lines to print."""
    finetuned, checks = practice_results(frozen)
    simple, own = frozen.simple, frozen.simple["own_camera"]
    compared = _Comparison()
    compared.scores("", details["scores"] + details["own_camera"]["scores"],
                    simple["cameras"] + own["cameras"] + finetuned["scores"])
    for column in final.COLUMNS:
        now = details["summary"][column] | {"own_camera": details["own_camera"]["summary"][column]}
        for method, entry in (simple["summary"][column] | {"own_camera": own["summary"][column]}).items():
            for key, value in entry.items():
                compared.number(method, f"{column}, {key}", now[method][key], value)
    for key, value in details["cannot_tell"]["practice"].items():
        compared.number("cannot tell", key, details["cannot_tell"][key], value)
    compared.scores("shortcut checks, ", details["shortcuts"]["scores"], checks["scores"])
    now, before = ({tag["cam_id"]: tag for tag in tags} for tags in (details["shortcuts"]["tags"], checks["tags"]))
    for cam_id in sorted(now.keys() | before.keys()):
        one, other = now.get(cam_id, {}), before.get(cam_id, {})
        for key in sorted(one.keys() | other.keys()):
            pair = one.get(key), other.get(key)
            if all(isinstance(value, int | float) for value in pair):
                compared.number("shortcut checks, tags", f"{cam_id}, {key}", *pair)
            elif pair[0] != pair[1]:
                compared.found.setdefault("shortcut checks, tags", []).append(
                    (f"{cam_id}, {key} ({pair[0]} now, {pair[1]} in practice)", None, None))
    return compared.text()
