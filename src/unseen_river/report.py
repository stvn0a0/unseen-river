"""Scores of fitted methods on a list of cameras, gains between them, and the
choice of the small layer's settings.

Nothing here knows which group of cameras it is given.
"""

import itertools
from typing import Protocol

import numpy as np
import pandas as pd

from unseen_river import small_layer, store
from unseen_river.baselines import local_day_of_year
from unseen_river.score import basin_range, close_date_mask, rank_agreement
from unseen_river.verdict import Gain

COLUMNS = ["cam_id", "huc4", "method", "all_pairs", "close_date"]
PENALTIES = (1, 3, 10, 30, 100, 300, 1000)
FOLDS = 5
LABELED_PHOTOS = 32


class Method(Protocol):
    def predict(self, cam: store.CameraRecord) -> np.ndarray: ...


def _row(cam: store.CameraRecord, method: str, pred: np.ndarray, keep=slice(None)) -> tuple:
    """One camera's line of the table, from the photos that keep picks."""
    pred, levels = pred[keep], cam.levels[keep]
    close = close_date_mask(local_day_of_year(cam.times[keep], cam.lon))
    return cam.cam_id, cam.huc4, method, rank_agreement(pred, levels), rank_agreement(pred, levels, close)


def evaluate(methods: dict[str, Method], cams: list[store.CameraRecord]) -> pd.DataFrame:
    """Every fitted method's score on every camera, on all pairs and close-date pairs.

    A camera with no score has NaN.
    """
    rows = [_row(cam, name, method.predict(cam) if cam.names else np.empty(0))
            for cam in cams for name, method in methods.items()]
    return pd.DataFrame(rows, columns=COLUMNS)


def evaluate_own_camera(cams: list[store.CameraRecord], settings: dict) -> pd.DataFrame:
    """The own-camera reference, as evaluate() would list it under "own_camera".

    Each camera is scored only on the photos the reference was not fitted on.
    """
    rows = []
    for cam in cams:
        pred = small_layer.own_camera_reference(cam, LABELED_PHOTOS, **settings)
        rows.append(_row(cam, "own_camera", pred, ~np.isnan(pred)))
    return pd.DataFrame(rows, columns=COLUMNS)


def table(rows: list[dict]) -> pd.DataFrame:
    """The table that rows, one dict per line with None for no score, were saved from."""
    return pd.DataFrame(rows, columns=COLUMNS).astype(dict.fromkeys(COLUMNS[3:], float))


def beside(value: float, limit: float) -> str:
    """The number with three decimals, or with more if those would put it on the wrong side of the limit."""
    for decimals in range(3, 10):
        text = f"{value:+.{decimals}f}"
        if np.sign(float(text) - limit) == np.sign(value - limit):
            return text
    return f"{value:+.0e}" if limit == 0 else repr(value)


def with_range(entry: dict, least: float | None = None) -> str:
    """A median and its range from a dict with median, low and high.

    The low end shows on which side of 0 it is, and the median on which side of least, if given.
    """
    median = f"{entry['median']:+.3f}" if least is None else beside(entry["median"], least)
    return f"{median} [{beside(entry['low'], 0)}, {entry['high']:+.3f}]"


def gain(df: pd.DataFrame, a: str, b: str, column: str) -> Gain:
    """Median over cameras of a's score minus b's, with its range over basins.

    Cameras where either score is NaN are left out. Raises ValueError if a camera
    has a line for only one of the two methods, or if none has both scores.
    """
    first, second = (df[df.method == name].set_index("cam_id") for name in (a, b))
    alone = first.index.symmetric_difference(second.index)
    if len(alone):
        raise ValueError(f"cameras with only one of {a} and {b}: {', '.join(alone)}")
    differences = first[column] - second[column].loc[first.index]
    return Gain(*basin_range(differences.to_numpy(float), first.huc4.tolist()))


def summary(df: pd.DataFrame, column: str) -> dict[str, dict]:
    """For each method: median, low, high and the number of cameras with a score.

    The first three are NaN for a method that no camera has a score for.
    """
    found = {}
    for method, rows in df.groupby("method", sort=False):
        values = rows[column].to_numpy(float)
        count = int(np.count_nonzero(~np.isnan(values)))
        median, low, high = basin_range(values, rows.huc4.tolist()) if count else (float("nan"),) * 3
        found[method] = dict(median=median, low=low, high=high, cameras=count)
    return found


def basin_folds(cams: list[store.CameraRecord], n: int = FOLDS) -> list[list[store.CameraRecord]]:
    """The cameras in n parts that share no basin, as even in number as whole basins allow.

    The same cameras give the same parts, in whatever order they come.
    """
    basins: dict[str, list[store.CameraRecord]] = {}
    for cam in sorted(cams, key=lambda cam: cam.cam_id):
        basins.setdefault(cam.huc4, []).append(cam)
    if len(basins) < n:
        raise ValueError(f"{n} folds need at least {n} basins, not {len(basins)}")
    folds = [[] for _ in range(n)]
    for basin in sorted(basins, key=lambda basin: (-len(basins[basin]), basin)):
        min(folds, key=len).extend(basins[basin])
    return folds


def choose_settings(train: list[store.CameraRecord], make=small_layer.SmallLayer) -> tuple[dict, list[dict]]:
    """The small layer's settings with the best median close-date score on train.

    Each camera is scored by a layer fitted without its basin. Ties go to the
    larger penalty, then the smaller photo size, then the backbone listed first.
    Returns the settings and every combination's score.
    """
    folds = basin_folds(train)
    scores = []
    for backbone, size, penalty in itertools.product(small_layer.BACKBONES, small_layer.SIZES, PENALTIES):
        settings = dict(backbone=backbone, size=size, penalty=penalty)
        tables = []
        for held_out in folds:
            method = make(**settings)
            method.fit([cam for fold in folds if fold is not held_out for cam in fold])
            tables.append(evaluate({"small_layer": method}, held_out))
        median = float(pd.concat(tables).close_date.median())
        print(f"{backbone} at {size}, penalty {penalty}: close-date median {median:.3f}", flush=True)
        scores.append(settings | dict(close_date=median))
    best = max(scores, key=lambda s: (s["close_date"], s["penalty"], -s["size"]))
    return {key: best[key] for key in ("backbone", "size", "penalty")}, scores
