"""Checks that a model reads the water, and not a shortcut such as snow, writing
in the photo or a camera that moved.

snowy() flags photos with snow or ice, view_change() and view_shifted() say
whether a camera's view moved, and check_cameras() and report_text() score a
model with and without each shortcut. Nothing here knows which group of cameras it is given, and
everything that opens a photo refuses the final-test cameras until the final test.
"""

import dataclasses
import functools
import math
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd

from unseen_river import captions, report, small_layer, store
from unseen_river.split import level_change

# Snow. The vision model that tells snow apart, at the size it was made for.
SNOW_BACKBONE, SNOW_SIZE = "siglip2", 224
SNOW_SENTENCES = ("a river with snow or ice", "a river with no snow or ice")
TEXT_LENGTH = 64  # SigLIP2 learned from sentences padded to this many tokens
# A photo is snowy if it is more like the first sentence than like the second by
# more than this. Raise or lower it only on training photos.
SNOW_THRESHOLD = 0.0

# A moved view. Monthly median photos are compared by their edges at this size
# (width, height), whatever the camera's own shape.
VIEW_SIZE = (256, 192)
MIN_MONTH_PHOTOS = 5  # a month with fewer is ignored: its median still shows passing things
# Two months differ if one is moved against the other by more than this share of
# the width. A mount swaying in the wind moves a view by a percent or two; a
# camera that was turned or remounted moves it by far more.
SHIFT_THRESHOLD = 0.05
# Phase correlation says how clear its best match is, from 0 to 1. Below this the
# two months can't be matched, and the shift it names counts for nothing. Chosen on
# made-up views from sharp to very faint: of the floors tried, it gave no false
# alarm and hardly any move read as "not moved".
MIN_RESPONSE = 0.2
MIN_MOVED_MONTHS = 2  # one odd month is not a lasting move
MOVED, NOT_MOVED, UNKNOWN = "moved", "not moved", "couldn't tell"
# Pixels this close to the caption cover's gray, in at least COVERED_SHARE of a
# camera's photos, are left out: a box that never moves would hide a move.
GRAY_WITHIN = 4
COVERED_SHARE = 0.3

# US Census regions. Any other state code, such as PR, is "other".
REGIONS = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA".split(),
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD".split(),
    "South": "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX".split(),
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA".split(),
}
# How much a camera's level moved. An exact 2 or 5 ft belongs to the group below.
LEVEL_GROUPS = {"1 to 2 ft": 2.0, "over 2 to 5 ft": 5.0, "over 5 ft": float("inf")}
FEW_CAMERAS = 5  # a group with fewer says little
PASS_SHARE = 0.9  # of the photos checked by eye, for the snow flag to pass
FULL_SHEET = 100  # photos in the check by eye; with fewer it is a weak check

# The names of check_cameras' three ways of scoring.
PAINTED, LEFT_IN, NO_SNOW = "painted over", "captions left in", "without snowy"


# Snow

def _embed_text(sentences: tuple[str, ...]) -> np.ndarray:
    """One unit vector per sentence, from the text half of the pinned model, on the processor."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    name, revision = small_layer.BACKBONES[SNOW_BACKBONE]
    pinned = dict(revision=revision, token=False)
    tokenizer = AutoTokenizer.from_pretrained(name, **pinned)
    model = AutoModel.from_pretrained(name, use_safetensors=True, dtype=torch.float32, **pinned).eval()
    tokens = tokenizer(list(sentences), padding="max_length", max_length=TEXT_LENGTH, return_tensors="pt")
    with torch.inference_mode():
        output = model.text_model(**tokens).pooler_output
    return torch.nn.functional.normalize(output, dim=1).numpy()


@functools.cache
def _cached_text(path) -> np.ndarray:
    if path.exists():
        with np.load(path, allow_pickle=False) as file:
            if file["sentences"].tolist() == list(SNOW_SENTENCES):
                return file["features"]
    rows = _embed_text(SNOW_SENTENCES)
    store.write_atomically(path, lambda file: np.savez(file, sentences=np.array(SNOW_SENTENCES), features=rows))
    return rows


def snow_text_file() -> Path:
    """Where the two sentences' vectors are kept, next to the photos' features."""
    name, revision = small_layer.BACKBONES[SNOW_BACKBONE]
    return (store.derived() / "cache" / "features" / name.replace("/", "--") / revision
            / f"text-{small_layer.FEATURES_VERSION}" / f"snow-{TEXT_LENGTH}.npz")


def _text_features() -> np.ndarray:
    return _cached_text(snow_text_file())


def snow_lead(cam: store.CameraRecord, device: str = "cuda") -> np.ndarray:
    """For each masked photo, how much more it is like snow or ice than like none.

    It is the difference of the two cosine similarities: above 0 is nearer the
    snow sentence. Raises FinalTestLocked for a final-test camera until the final test.
    """
    store.check_camera(cam.cam_id)  # before any cached row is read
    if not cam.names:
        return np.empty(0)
    rows = small_layer.features(cam.cam_id, cam.names, SNOW_BACKBONE, SNOW_SIZE, device)
    text = _text_features()
    # A photo's features begin with the model's pooled output at length 1, which
    # is what SigLIP2 compares with a sentence.
    similarity = rows[:, :text.shape[1]] @ text.T
    return (similarity[:, 0] - similarity[:, 1]).astype(float)


def snowy(cam: store.CameraRecord, threshold: float = SNOW_THRESHOLD, device: str = "cuda") -> np.ndarray:
    """True for each of the camera's photos that shows snow or ice."""
    return snow_lead(cam, device) > threshold


# A moved view

def _gray_and_cover(cam_id: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """A masked photo small and in grayscale, and where it is painted over."""
    color = np.asarray(store.open_photo(cam_id, name, masked=True))
    near = (np.abs(color.astype(np.int16) - np.array(captions.GRAY, np.int16)) <= GRAY_WITHIN).all(axis=2)
    gray = cv2.resize(cv2.cvtColor(color, cv2.COLOR_RGB2GRAY), VIEW_SIZE, interpolation=cv2.INTER_AREA)
    cover = cv2.resize(near.astype(np.float32), VIEW_SIZE, interpolation=cv2.INTER_AREA) > 0.5
    return gray, cover


def _monthly_edges(cam: store.CameraRecord) -> list[np.ndarray]:
    """The edges of each month's median photo, oldest first, for months with enough photos."""
    months: dict[np.datetime64, list[np.ndarray]] = {}
    covered = np.zeros(VIEW_SIZE[::-1])
    for time, name in zip(cam.times, cam.names):
        gray, cover = _gray_and_cover(cam.cam_id, name)
        months.setdefault(time.astype("datetime64[M]"), []).append(gray)
        covered += cover
    # Widened, so that the outline of a box is left out with it.
    boxes = cv2.dilate((covered >= COVERED_SHARE * max(len(cam.names), 1)).astype(np.uint8), np.ones((5, 5))) > 0
    edges = []
    for month in sorted(months):
        if len(months[month]) >= MIN_MONTH_PHOTOS:
            median = np.median(np.stack(months[month]), axis=0).astype(np.float32)
            strength = cv2.magnitude(cv2.Sobel(median, cv2.CV_32F, 1, 0), cv2.Sobel(median, cv2.CV_32F, 0, 1))
            # An edge strength is never below 0, and that average level under the window
            # would be the same fixed shape in every month, which a match locks onto.
            if not boxes.all():
                strength -= strength[~boxes].mean()
            strength[boxes] = 0
            edges.append(strength)
    return edges


def view_change(cam: store.CameraRecord) -> str:
    """MOVED, NOT_MOVED or UNKNOWN: whether the camera's view moved and stayed moved.

    Every month's median is matched with every other's. The month that the most
    others agree with is the reference, so it can be from before a move or after
    it. A match that isn't clear counts neither way. The view MOVED if at least
    MIN_MOVED_MONTHS months (one, if there are only two) are shifted against the
    reference. Otherwise it did NOT_MOVE if at least half of the other months are
    found in place. Failing both, or with fewer than two usable months, UNKNOWN.
    """
    store.check_camera(cam.cam_id)
    edges = _monthly_edges(cam)
    if len(edges) < 2:
        return UNKNOWN
    window = cv2.createHanningWindow(VIEW_SIZE, cv2.CV_32F)
    moved = np.zeros((len(edges), len(edges)), bool)
    same = moved.copy()
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            (right, down), response = cv2.phaseCorrelate(edges[i], edges[j], window)
            if response >= MIN_RESPONSE:
                far = np.hypot(right, down) / VIEW_SIZE[0] > SHIFT_THRESHOLD
                moved[i, j] = moved[j, i] = far
                same[i, j] = same[j, i] = not far
    reference = int(np.argmax(same.sum(axis=1)))
    others = len(edges) - 1
    if moved[reference].sum() >= min(MIN_MOVED_MONTHS, others):
        return MOVED
    return NOT_MOVED if 2 * same[reference].sum() >= others else UNKNOWN


def view_shifted(cam: store.CameraRecord) -> bool:
    """True if view_change() finds that the view MOVED."""
    return view_change(cam) == MOVED


# Groups

def without(cam: store.CameraRecord, drop: np.ndarray) -> store.CameraRecord:
    """A copy of the camera without the photos where drop is True. extra stays as it is."""
    if drop.dtype != bool or drop.shape != (len(cam.names),):
        raise ValueError("drop must hold one True or False per photo")
    return dataclasses.replace(cam, times=cam.times[~drop], levels=cam.levels[~drop],
                               names=[name for name, gone in zip(cam.names, drop) if not gone])


def region(state: str) -> str:
    return next((name for name, states in REGIONS.items() if state in states), "other")


def level_group(cam: store.CameraRecord) -> str:
    """The LEVEL_GROUPS entry for the range of the camera's sampled levels.

    A range under 1 ft, which only left-out bad photos can cause, counts in the first.
    """
    if not cam.names:
        return "no photos"
    change = level_change(cam.levels)
    return next(name for name, most in LEVEL_GROUPS.items() if change <= most)


# Scores

class Model(Protocol):
    def predict(self, cam: store.CameraRecord, masked: bool = True) -> np.ndarray: ...


class _CaptionsLeftIn:
    """The same fitted model, shown the photos as downloaded."""

    def __init__(self, model: Model):
        self.model = model

    def predict(self, cam):
        return self.model.predict(cam, masked=False)


def check_cameras(model: Model, cams: list[store.CameraRecord],
                  device: str = "cuda") -> tuple[pd.DataFrame, pd.DataFrame]:
    """The model's scores and each camera's tags.

    The first table is report.evaluate's, with every camera scored as PAINTED,
    LEFT_IN and NO_SNOW. The second has a row per camera: cam_id, photos, snowy
    (how many), tidal, view (from view_change), change (of the level, in ft), level
    (its group), state and region. device is for the snow flag; the model has its
    own.
    """
    snow = [snowy(cam, device=device) for cam in cams]
    tags = pd.DataFrame([dict(
        cam_id=cam.cam_id, photos=len(cam.names), snowy=int(flags.sum()),
        tidal="tidal" if cam.tidal else "not tidal", view=view_change(cam),
        change=level_change(cam.levels) if cam.names else np.nan, level=level_group(cam),
        state=cam.state, region=region(cam.state)) for cam, flags in zip(cams, snow)])
    scores = pd.concat([
        report.evaluate({PAINTED: model, LEFT_IN: _CaptionsLeftIn(model)}, cams),
        report.evaluate({NO_SNOW: model}, [without(cam, flags) for cam, flags in zip(cams, snow)]),
    ], ignore_index=True)
    return scores, tags


def _cells(median: float, low: float, high: float, cameras: int) -> str:
    return f"{median:+.3f} [{low:+.3f}, {high:+.3f}] | {cameras}" if cameras else "no score | 0"


def _row(name: str, by_column: list[tuple]) -> str:
    """A table row from (median, low, high, cameras) for all pairs, then for close-date pairs."""
    note = "too few cameras to mean much" if min(found[3] for found in by_column) < FEW_CAMERAS else ""
    return f"| {name} | " + " | ".join(_cells(*found) for found in by_column) + f" | {note} |"


def _score_row(name: str, rows: pd.DataFrame) -> str:
    """The row for one method's scores on some cameras."""
    found = []
    for column in ("all_pairs", "close_date"):
        entry = next(iter(report.summary(rows, column).values()), None)
        found.append(tuple(entry.values()) if entry else (np.nan, np.nan, np.nan, 0))
    return _row(name, found)


def _difference_row(scores: pd.DataFrame) -> str:
    """Captions left in minus painted over, over the cameras that have both scores."""
    found = []
    for column in ("all_pairs", "close_date"):
        both = scores[scores.method.isin([PAINTED, LEFT_IN])].pivot(
            index="cam_id", columns="method", values=column).dropna()
        if len(both):
            found.append((*report.gain(scores, LEFT_IN, PAINTED, column), len(both)))
        else:
            found.append((np.nan, np.nan, np.nan, 0))
    return _row("left in minus painted over, camera by camera", found)


def _table(first: str, rows: list[str]) -> str:
    head = (f"| {first} | All pairs | Cameras | Close-date pairs | Cameras | |\n"
            "|---|---|---|---|---|---|\n")
    return head + "\n".join(rows)


def _camera_table(painted: pd.DataFrame, tags: pd.DataFrame) -> str:
    """One line per camera, with its scores on the painted-over photos."""
    scores = painted.set_index("cam_id")
    lines = ["| Camera | State | Level change | Tidal | View | All pairs | Close-date pairs |",
             "|---|---|---|---|---|---|---|"]
    for tag in tags.itertuples():
        both = [scores.at[tag.cam_id, column] for column in ("all_pairs", "close_date")]
        both = ["no score" if np.isnan(score) else f"{score:+.3f}" for score in both]
        change = "no photos" if np.isnan(tag.change) else f"{tag.change:.1f} ft"
        lines.append(f"| {tag.cam_id} | {tag.state} | {change} | {tag.tidal} | {tag.view} | {both[0]} | {both[1]} |")
    return "\n".join(lines)


def read_eye_check(path: Path) -> dict | None:
    """The check of the snow flag by eye from snow_check.json, or None if there is no file.

    Raises ValueError if the file can't be what was meant.
    """
    check = store.read_json(path, None)
    if check is None and not path.exists():
        return None

    def bad(why: str) -> ValueError:
        return ValueError(f'{path}: {why}. It must hold {{"right": N, "shown": M, "threshold": T}}.')

    if not isinstance(check, dict):
        raise bad("it must hold one object with three keys")
    keys = {"right", "shown", "threshold"}
    wrong = [f"{what} {', '.join(sorted(names))}"
             for what, names in (("missing", keys - set(check)), ("unknown", set(check) - keys)) if names]
    if wrong:
        raise bad("; ".join(wrong))
    right, shown, threshold = check["right"], check["shown"], check["threshold"]
    if not (type(right) is int and type(shown) is int and 0 <= right <= shown and 0 < shown <= FULL_SHEET):
        raise bad(f"right and shown must be whole numbers, with right at most shown and shown from 1 to {FULL_SHEET}")
    if type(threshold) not in (int, float):
        raise bad("threshold must be a number")
    return check


def eye_check_line(check: dict | None) -> str:
    """How the check of the snow flag by eye went, from snow_check.json's content."""
    if check is None:
        result = "not checked yet."
    elif check["threshold"] != SNOW_THRESHOLD:
        result = f"not checked yet (the last check was at threshold {check['threshold']:g})."
    elif check["shown"] < FULL_SHEET:
        result = (f"{check['right']} of {check['shown']} right. Only {check['shown']} photos were shown, "
                  f"not {FULL_SHEET}, so this is a weak check.")
    else:
        needed = math.ceil(PASS_SHARE * check["shown"])
        passed = "passes" if check["right"] >= needed else f"fails (it takes {needed})"
        result = f"{check['right']} of {check['shown']} right, which {passed}."
    return f"Snow flag checked by eye: {result}"


def check_sections(scores: pd.DataFrame, tags: pd.DataFrame, eye_check: dict | None) -> str:
    """The Markdown sections on each shortcut, from check_cameras' two tables and read_eye_check's result."""
    by_method = {method: rows for method, rows in scores.groupby("method", sort=False)}
    painted = by_method[PAINTED]
    unscored = {method: set(rows.cam_id[rows.close_date.isna()]) for method, rows in by_method.items()}
    lost = len(unscored[NO_SNOW] - unscored[PAINTED])
    splits = {
        "Tidal": ("tidal", ["tidal", "not tidal"]),
        "View shift": ("view", [MOVED, NOT_MOVED, UNKNOWN]),
        "Level change": ("level", list(LEVEL_GROUPS)),
        "Region": ("region", [*REGIONS, "other"]),
    }
    split_tables = "\n\n".join(
        f"## {title}\n\n" + _table("Cameras that are", [
            _score_row(group, painted[painted.cam_id.isin(tags.cam_id[tags[column] == group])])
            for group in groups])
        for title, (column, groups) in splits.items())

    return f"""## Snow and ice

{tags.snowy.sum()} of {tags.photos.sum()} photos are flagged as showing snow or ice (threshold {SNOW_THRESHOLD:g}).
{lost} camera{" has" if lost == 1 else "s have"} no close-date score without snowy photos, though with them there is one.
{eye_check_line(eye_check)}

{_table("Photos", [_score_row("all photos", painted),
                   _score_row("without snowy photos", by_method[NO_SNOW])])}

## Captions

The model is the same, fitted on painted-over photos. Only what it is shown changes. The two scores should
barely differ.

{_table("Captions", [_score_row("painted over", painted), _score_row("left in", by_method[LEFT_IN]),
                     _difference_row(scores)])}

{split_tables}

A view counts as moved if monthly median photos are shifted by more than {SHIFT_THRESHOLD:.0%} of the width for at
least {MIN_MOVED_MONTHS} months. "{UNKNOWN}" means too few months, or months too unlike to be matched, so a move
could be hiding there. "{NOT_MOVED}" can also hide a move when some months couldn't be compared. Level change is the range of a camera's sampled gauge levels, and an exact 2 or 5 ft
counts in the lower group. Regions are the US Census regions of the camera's state."""


def report_text(scores: pd.DataFrame, tags: pd.DataFrame, heading: str, eye_check: dict | None = None) -> str:
    """shortcuts.md from check_cameras' two tables.

    heading says which model and cameras. eye_check is the result of the check of
    the snow flag by eye: right, shown and threshold, or None.
    """
    return f"""# Shortcut checks

{heading}

Each score is the median over cameras with its 95% range from resampling river basins. A group of fewer than
{FEW_CAMERAS} cameras is marked: its number means little, and so does its range.

{check_sections(scores, tags, eye_check)}

## Each camera

Scores are on painted-over photos, all of them.

{_camera_table(scores[scores.method == PAINTED], tags)}
"""
