"""The final test: what has to be so before it, its steps, and the rehearsal's comparison.

run() does the same for the final cameras and, in a rehearsal, for the practice
cameras. Each step's result is saved in the steps folder before the next begins,
and every later step works from what was saved. So a run that goes on after a
crash ends with the same files as one that was never stopped.

Nothing here opens the final-test guard. Only scripts/07_final_test.py does.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from unseen_river import (abstain, baselines, captions, final_report, finetune, freeze, lock, report, shortcuts,
                          small_layer, store)
from unseen_river.verdict import Gain, final_verdict

METHODS = ("season", "season_near", "brightness", "water", "small_layer", "finetuned")
COLUMNS = ("all_pairs", "close_date")
STEPS = ("cover", "cameras", *(f"predictions-{method}" for method in METHODS), "own_camera", "shortcuts",
         "cannot_tell")
STARTED, DETAILS, PAGE = "STARTED.txt", "result.json", "RESULT.md"
PASSED = "PASSED.txt"  # in the rehearsal's folder: the checksums of what it was run with
TOLERANCE = 1e-9  # between the rehearsal's numbers and the practice results


class NotReady(Exception):
    """The final test can't start, or can't go on."""


def final_folder() -> Path:
    return store.ROOT / "results" / "final"


def rehearsal_folder() -> Path:
    return store.DATA / "rehearsal"


# Before a run

def _git(*command: str) -> str:
    done = subprocess.run(["git", "-C", str(store.ROOT), *command], capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise NotReady(f"git {command[0]} failed: {done.stderr.strip()}")
    return done.stdout


def _check_committed(resuming: bool) -> None:
    """Everything but ignored files is committed, except what the run being resumed wrote itself."""
    own = {f"?? results/final/{name}{part}" for part in ("", ".part")
           for name in (STARTED, DETAILS, PAGE, *(f"steps/{step}.json" for step in STEPS))}
    changed = [line for line in _git("status", "--porcelain", "--untracked-files=all").splitlines()
               if not (resuming and line in own)]
    if changed:
        raise NotReady(f"the working tree has changes that are not committed: {', '.join(changed)}")
    needed = [lock.LOCK_FILE, freeze.FREEZE_FILE,
              *(name for name in freeze.names(store.ROOT) if not name.startswith("data/"))]
    absent = set(needed) - set(_git("ls-files").splitlines())
    if absent:
        raise NotReady(f"{', '.join(sorted(absent))} is not committed")


def check_photos(group: str) -> None:
    """Raise NotReady unless every photo of the group is downloaded or recorded as bad. Reads no level."""
    bad = store.bad_photos()
    try:
        wanted = store.download_list(group)
    except FileNotFoundError as error:
        raise NotReady(f"{error.filename} is missing") from error
    missing = sum(not store.photo_path(cam_id, name, masked=False).exists()
                  for cam_id, names in wanted.items()
                  for name in names if name not in bad.get(cam_id, {}))
    if missing:
        raise NotReady(f"{missing} {group} photo{' is' if missing == 1 else 's are'} neither downloaded nor recorded "
                       "as bad: run scripts/04_photos.py download")


def read_started() -> dict[str, str]:
    """STARTED.txt's lines as started (the time), commit and freeze."""
    lines = (final_folder() / STARTED).read_text(encoding="utf-8").splitlines()
    found = dict(line.split(" ", 1) for line in lines if " " in line)
    if set(found) != {"started", "commit", "freeze"}:
        raise NotReady(f"results/final/{STARTED} can't be read")
    return found


def check_ready(resuming: bool) -> dict[str, str]:
    """The commit and the checksum of FREEZE.txt, once everything is as it must be before the guard is opened.

    Raises NotReady with the reason if anything isn't. Writes nothing.
    """
    folder = final_folder()
    if resuming:
        if not (folder / STARTED).exists():
            raise NotReady(f"results/final/{STARTED} is missing, so there is no run to resume")
        if (folder / PAGE).exists():
            raise NotReady("the final test has finished, and it runs once")
    elif (folder / STARTED).exists():
        raise NotReady(f"results/final/{STARTED} exists: the final test was started already, and it runs once. "
                       "If it crashed, go on with --resume")
    elif folder.exists() and any(folder.iterdir()):
        raise NotReady("results/final holds files, though no run was started")
    try:
        lock.check(store.ROOT)
        freeze.check(store.ROOT)
    except lock.LockBroken as error:
        raise NotReady(str(error)) from error
    _check_committed(resuming)
    now = dict(commit=_git("rev-parse", "HEAD").strip(), freeze=lock.checksum(store.ROOT / freeze.FREEZE_FILE))
    if resuming:
        started = read_started()
        for what, value in now.items():
            if started[what] != value:
                raise NotReady(f"the run was started with {what} {started[what]}, and it is {value} now")
    try:
        baselines.check_card()
    except RuntimeError as error:
        raise NotReady(str(error)) from error
    check_photos("final")
    return now


# The frozen methods

@dataclass
class Frozen:
    """What the practice steps settled, and every method ready to score."""

    simple: dict  # simple.json
    decision: dict  # decision.json
    rule: dict  # abstain.json
    methods: dict[str, report.Method]


def simple_methods(settings: dict) -> dict[str, report.Method]:
    """The simple methods, not fitted yet. settings are the small layer's."""
    return {"season": baselines.Season(), "season_near": baselines.SeasonNear(), "brightness": baselines.Brightness(),
            "water": baselines.WaterAmount(), "small_layer": small_layer.SmallLayer(**settings)}


def load_frozen() -> Frozen:
    root = store.ROOT
    simple, decision = (store.read_json(root / name, None) for name in (freeze.SIMPLE, freeze.DECISION))
    rule = abstain.saved_rule(abstain.model_id(decision, simple["settings"], root), root / freeze.RULE)
    methods = simple_methods(simple["settings"])
    for name in freeze.FITTED:
        methods[name].load_fit(freeze.fitted_file(root, name))
    methods["finetuned"] = finetune.FineTuned(root / decision["run"])
    return Frozen(simple, decision, rule, methods)


# The steps

class _Saved:
    """A method that gives its saved predictions."""

    def __init__(self, predictions: dict[str, list[float]]):
        self.predictions = predictions

    def predict(self, cam):
        return np.array(self.predictions[cam.cam_id], dtype=float)


class _PartlySaved:
    """A model that gives its saved predictions for a camera's covered photos, and scores anything else."""

    def __init__(self, model: shortcuts.Model, predictions: dict[str, list[float]]):
        self.model, self.saved = model, _Saved(predictions)

    def predict(self, cam, masked=True):
        if masked and len(cam.names) == len(self.saved.predictions[cam.cam_id]):  # none was taken out
            return self.saved.predict(cam)
        return self.model.predict(cam, masked=masked)


def _cover(group: str, say) -> dict:
    """Cover the group's photos. Returns its bad photos."""
    wanted = store.download_list(group)
    _, missing = captions.cover_cameras(wanted, say)
    if missing:
        raise RuntimeError(f"{missing} photos to cover are not downloaded")
    bad = store.bad_photos()
    return {cam_id: bad[cam_id] for cam_id in wanted if cam_id in bad}


def _predict(method: report.Method, cams: list[store.CameraRecord]) -> dict[str, list[float]]:
    found = {}
    for cam in cams:
        pred = np.asarray(method.predict(cam) if cam.names else [], dtype=float)
        if pred.shape != cam.levels.shape or not np.all(np.isfinite(pred)):
            raise ValueError(f"camera {cam.cam_id} needs one finite score for each photo")
        found[cam.cam_id] = pred.tolist()
    return found


def _check_shortcuts(model: shortcuts.Model, cams: list[store.CameraRecord]) -> dict:
    scores, tags = shortcuts.check_cameras(model, cams)
    return dict(scores=scores.to_dict("records"), tags=tags.to_dict("records"))


def _cannot_tell(rule: dict, cams: list[store.CameraRecord], predictions: dict[str, list[float]]) -> dict:
    gaps, right, weights, cameras = abstain.camera_pairs(cams, [predictions[cam.cam_id] for cam in cams])
    answered, accuracy = abstain.apply_rule(rule, gaps, right, weights)
    return dict(answered=answered, accuracy=accuracy, cameras=cameras, pairs=len(gaps))


def as_good_as_the_model(close_gains: dict[str, Gain]) -> list[str]:
    """Brightness and water amount, if the model's close-date gain over them doesn't have its whole range above 0."""
    return [name for name in ("brightness", "water") if not close_gains[name].low > 0]


def run(group: str, out: Path, frozen: Frozen, stamp: dict, say) -> dict:
    """Score the group's cameras with every method, and write RESULT.md and result.json in out.

    Goes on from the steps saved in out. stamp goes into result.json as it is.
    Returns result.json's content.
    """
    rehearsal = group != "final"

    def step(name: str, make):
        path = out / "steps" / f"{name}.json"
        saved = store.read_json(path, None)
        if saved is None:
            say(f"{name}: working")
            store.write_json(path, store.without_nan(dict(rehearsal=rehearsal, result=make())))
            saved = store.read_json(path, None)
        else:
            say(f"{name}: saved already")
        if saved["rehearsal"] != rehearsal:
            raise ValueError(f"{path} belongs to a {'rehearsal' if saved['rehearsal'] else 'final test'}")
        return saved["result"]

    step("cover", lambda: _cover(group, say))
    cams = store.records(group)
    seen = dict(fingerprint=finetune.fingerprint(cams),
                cameras=[dict(cam_id=cam.cam_id, huc4=cam.huc4, photos=len(cam.names)) for cam in cams])
    if step("cameras", lambda: seen) != seen:
        raise RuntimeError("the cameras, their photos or their levels have changed since this run was started")

    ships = frozen.decision["ships"]
    predictions = {name: step(f"predictions-{name}", lambda: _predict(frozen.methods[name], cams)) for name in METHODS}
    scores = report.evaluate({name: _Saved(found) for name, found in predictions.items()}, cams)
    own = report.table(step("own_camera", lambda: report.evaluate_own_camera(
        cams, frozen.simple["settings"]).to_dict("records")))
    checks = step("shortcuts", lambda: _check_shortcuts(
        _PartlySaved(frozen.methods[ships], predictions[ships]), cams))
    cannot_tell = step("cannot_tell", lambda: _cannot_tell(frozen.rule, cams, predictions[ships]))

    summary = {column: report.summary(scores, column) for column in COLUMNS}
    gains = {column: {other: report.gain(scores, ships, other, column) for other in METHODS if other != ships}
             for column in COLUMNS}
    close = gains["close_date"]
    verdict = final_verdict(summary["all_pairs"][ships]["median"], close)
    details = store.without_nan(dict(
        rehearsal=rehearsal, **stamp, ships=ships, model=frozen.rule["model"], verdict=verdict,
        ending=final_report.ENDINGS[verdict],
        as_good_as_the_model=as_good_as_the_model(close),
        practice_gain_over_small=frozen.decision["gain_over_small"],
        cameras=seen["cameras"], summary=summary,
        gains={column: {other: gain._asdict() for other, gain in found.items()} for column, found in gains.items()},
        finetuned_over_small={
            column: report.gain(scores, "finetuned", "small_layer", column)._asdict() for column in COLUMNS},
        scores=scores.to_dict("records"),
        own_camera=dict(labeled_photos=report.LABELED_PHOTOS, scores=own.to_dict("records"),
                        summary={column: report.summary(own, column)["own_camera"] for column in COLUMNS}),
        cannot_tell=cannot_tell | dict(
            practice={key: frozen.rule[key] for key in ("answered", "accuracy", "cameras")}),
        shortcuts=checks))
    sections = shortcuts.check_sections(report.table(checks["scores"]), pd.DataFrame(checks["tags"]),
                                        final_report.SNOW_FLAG)
    text = final_report.page(details, sections)
    store.write_json(out / DETAILS, details)
    store.write_atomically(out / PAGE, lambda file: file.write(text.encode()))  # last: with it the run is finished
    say(text)
    return details


# The rehearsal's comparison

def _rows(rows: list[dict]) -> dict[tuple[str, str], tuple]:
    return {(row["cam_id"], row["method"]): (row["all_pairs"], row["close_date"]) for row in rows}


def _same(found: float | None, expected: float | None) -> bool:
    if found is None or expected is None:
        return found is expected
    return abs(found - expected) <= TOLERANCE


def differences(details: dict, frozen: Frozen) -> list[str]:
    """Every number of a rehearsal that isn't the one the practice steps found."""
    finetuned = store.read_json(store.ROOT / frozen.decision["run"] / finetune.SCORES_FILE, None)
    if finetuned is None:
        return [f"{frozen.decision['run']}/{finetune.SCORES_FILE} is missing"]
    simple, own = frozen.simple, frozen.simple["own_camera"]
    found = _rows(details["scores"] + details["own_camera"]["scores"])
    expected = _rows(simple["cameras"] + own["cameras"] + finetuned["scores"])
    different = [f"{cam_id}, {method}: only in {'the rehearsal' if (cam_id, method) in found else 'practice'}"
                 for cam_id, method in sorted(found.keys() ^ expected.keys())]

    def compare(what: str, now, before) -> None:
        if not _same(now, before):
            different.append(f"{what}: {now} now, {before} in practice")

    for cam_id, method in sorted(found.keys() & expected.keys()):
        for column, *pair in zip(COLUMNS, found[cam_id, method], expected[cam_id, method]):
            compare(f"{cam_id}, {method}, {column}", *pair)
    for column in COLUMNS:
        now = details["summary"][column] | {"own_camera": details["own_camera"]["summary"][column]}
        for method, entry in (simple["summary"][column] | {"own_camera": own["summary"][column]}).items():
            for key, value in entry.items():
                compare(f"{method}, {column}, {key}", now[method][key], value)
    for key, value in details["cannot_tell"]["practice"].items():
        compare(f"cannot tell, {key}", details["cannot_tell"][key], value)
    return different
