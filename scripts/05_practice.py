"""Step 5: score the simple methods on the practice cameras.

The small layer's settings are picked inside the training cameras. Then every
method is fitted on the training cameras and scored on the practice cameras.
Prints the tables and writes results/practice/simple.json.

Run it after scripts/04_photos.py has downloaded and covered the photos. It needs
the graphics card with 12 GB free. Model features and water amounts are kept in
data/cache, so a second run is much quicker.
"""

import argparse
import math
import sys
from pathlib import Path

from unseen_river import baselines, lock, report, small_layer, store

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "practice" / "simple.json"
COLUMNS = {"all_pairs": "all pairs", "close_date": "close-date pairs"}
SMALL_LAYER_LEAST = 0.15  # below this on all pairs, something is probably wrong


def load() -> tuple[list, list]:
    """The training and practice cameras.

    Stops with a message if something isn't there yet or a locked file has changed.
    """
    if not store.SPLIT.exists():
        sys.exit(f"{store.SPLIT} is missing: run scripts/03_split.py first.")
    try:
        lock.check(ROOT)
    except lock.LockBroken as error:
        sys.exit(f"{error}. Nothing is fitted unless the files that scripts/lock_rules.py locked are unchanged.")
    try:
        train, practice = store.records("train"), store.records("practice")
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing: run scripts 01 to 03 first.")
    missing = sum(not store.photo_path(cam.cam_id, name, masked=True).exists()
                  for cam in train + practice
                  for name in cam.names + [sample.name for sample in cam.extra])
    if missing:
        sys.exit(f"{missing} photos have no covered copy: run scripts/04_photos.py download, then cover.")
    return train, practice


def without_nan(value):
    """The same value with None for every NaN, which plain JSON can't hold."""
    if isinstance(value, dict):
        return {key: without_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_nan(item) for item in value]
    return None if isinstance(value, float) and math.isnan(value) else value


def shown(entry: dict) -> str:
    if not entry.get("cameras", 1):
        return "no score"
    text = f"{entry['median']:+.3f} [{entry['low']:+.3f}, {entry['high']:+.3f}]"
    return f"{text} n={entry['cameras']}" if "cameras" in entry else text


def print_table(title: str, names: list[str], by_column: dict) -> None:
    print(f"\n{title}")
    print(f"{'':14}" + "".join(f"{label:32}" for label in COLUMNS.values()))
    for name in names:
        print(f"{name:14}" + "".join(f"{shown(by_column[column][name]):32}" for column in COLUMNS))


def run(out: Path, segmenter=None) -> None:
    """Choose the settings, fit, score, print and write the results to out."""
    train, practice = load()
    print(f"{len(train)} training cameras, {len(practice)} practice cameras", flush=True)
    print("\nPicking the small layer's settings inside the training cameras:", flush=True)
    settings, cross_validation = report.choose_settings(train)
    print(f"picked: {settings['backbone']} at {settings['size']}, penalty {settings['penalty']}")

    methods = {
        "season": baselines.Season(),
        "season_near": baselines.SeasonNear(),
        "brightness": baselines.Brightness(),
        "water": baselines.WaterAmount(segmenter),
        "small_layer": small_layer.SmallLayer(**settings),
    }
    for name, method in methods.items():
        print(f"fitting {name}", flush=True)
        method.fit(train)
    print("scoring the practice cameras", flush=True)
    scores = report.evaluate(methods, practice)
    reference = report.evaluate_own_camera(practice, settings)

    summary = {column: report.summary(scores, column) for column in COLUMNS}
    median = summary["all_pairs"]["small_layer"]["median"]
    if not median >= SMALL_LAYER_LEAST:  # NaN too. Before the gains, which can't be taken without a score.
        print(f"\nWARNING: the small layer's all-pairs median is {median:.3f}, not {SMALL_LAYER_LEAST} or more: "
              "look for a bug before going on.", flush=True)

    others = [name for name in methods if name != "small_layer"]
    results = dict(
        settings=settings,
        cross_validation=cross_validation,
        summary=summary,
        gains={column: {other: report.gain(scores, "small_layer", other, column)._asdict()
                        for other in others} for column in COLUMNS},
        cameras=scores.to_dict("records"),
        own_camera=dict(
            labeled_photos=report.LABELED_PHOTOS,
            summary={column: report.summary(reference, column)["own_camera"] for column in COLUMNS},
            cameras=reference.to_dict("records")))

    print_table("Median score on practice cameras [95% range], n cameras", list(methods), results["summary"])
    print_table("Gain of small_layer over each method", others, results["gains"])
    print_table(
        f"For reference, not a rival: the small layer trained on {report.LABELED_PHOTOS} labeled photos of the\n"
        "same camera, and scored on fewer photos (the ones it was not fitted on)",
        ["own_camera"], {column: {"own_camera": results["own_camera"]["summary"][column]} for column in COLUMNS})

    store.write_json(out, without_nan(results))
    print(f"\nWrote {out}")


def main() -> None:
    argparse.ArgumentParser(description="Score the simple methods on the practice cameras.").parse_args()
    run(RESULTS)


if __name__ == "__main__":
    main()
