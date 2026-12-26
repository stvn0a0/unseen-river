"""The steps of the final test.

run() does the same for the final cameras and, in a rehearsal, for the practice
cameras. Each step's result is saved in the steps folder before the next begins,
and every later step works from what was saved. So a run that goes on after a
crash ends with the same files as one that was never stopped.

ready.py has what must be so before it, and rehearsal.py what a rehearsal adds.
Nothing here opens the final-test guard. Only scripts/07_final_test.py does.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from unseen_river import (abstain, baselines, captions, final_report, finetune, freeze, report, shortcuts,
                          small_layer, store)
from unseen_river.verdict import Gain, final_verdict

METHODS = ("season", "season_near", "brightness", "water", "small_layer", "finetuned")
COLUMNS = ("all_pairs", "close_date")
UNREADABLE = "unreadable"  # not a step, but saved like one while covering
STEPS = (UNREADABLE, "cover", "cameras", *(f"predictions-{method}" for method in METHODS), "own_camera", "shortcuts",
         "cannot_tell")
STARTED, DETAILS, PAGE = "STARTED.txt", "result.json", "RESULT.md"


def final_folder() -> Path:
    return store.ROOT / "results" / "final"


def step_file(out: Path, name: str) -> Path:
    return out / "steps" / f"{name}.json"


def unreadable(out: Path) -> dict[str, dict[str, str]]:
    """The photos that the run in out found to be bad while covering, by camera, with the problem."""
    path = step_file(out, UNREADABLE)
    return store.read_object(path, "result")["result"] if path.exists() else {}


# The frozen methods

@dataclass
class Frozen:
    """What the practice steps settled, and every method ready to score."""

    simple: dict  # simple.json
    decision: dict  # decision.json
    rule: dict  # abstain.json
    eye_check: dict | None  # snow_check.json
    methods: dict[str, report.Method]


def simple_methods(settings: dict) -> dict[str, report.Method]:
    """The simple methods, not fitted yet. settings are the small layer's."""
    return {"season": baselines.Season(), "season_near": baselines.SeasonNear(), "brightness": baselines.Brightness(),
            "water": baselines.WaterAmount(), "small_layer": small_layer.SmallLayer(**settings)}


def load_frozen() -> Frozen:
    root = store.ROOT
    simple = store.read_object(root / freeze.SIMPLE, "settings", "cameras", "summary", "own_camera")
    decision = store.read_object(root / freeze.DECISION, "ships", "run", "inputs", "gain_over_small")
    rule = store.read_object(root / freeze.RULE, "answered", "accuracy", "cameras") | abstain.saved_rule(
        abstain.model_id(decision, simple["settings"], root), root / freeze.RULE)
    eye_check = shortcuts.read_eye_check(root / freeze.SNOW_CHECK)
    methods = simple_methods(simple["settings"])
    for name in freeze.FITTED:
        methods[name].load_fit(freeze.fitted_file(root, name))
    methods["finetuned"] = finetune.FineTuned(root / decision["run"])
    return Frozen(simple, decision, rule, eye_check, methods)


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


def _cover(group: str, out: Path, cameras: dict | None, say) -> dict:
    """Cover the group's photos. Returns the photos that were bad before this run, and those found to be bad now.

    A photo found now is saved in this run's own file before it goes in
    data/bad_photos.json, so that a resumed run can tell its own additions.
    """
    found = unreadable(out)
    bad = store.bad_photos()
    store.record_bad(bad, [(cam_id, name, why) for cam_id, names in found.items() for name, why in names.items()
                           if name not in bad.get(cam_id, {})])  # those of a run that died between the two files

    def record(cam_id: str, name: str, problem: str) -> None:
        found.setdefault(cam_id, {})[name] = problem
        store.write_json(step_file(out, UNREADABLE), dict(rehearsal=group != "final", result=found))

    def cover(cam_id: str, name: str) -> None:
        if cameras is not None and not freeze.photo_is_frozen(cameras, cam_id, name):
            problem = store.photo_problem(store.photo_path(cam_id, name, masked=False).read_bytes())
            if not problem:
                raise RuntimeError(f"the original photo {cam_id}/{name} is not the frozen one")
            raise ValueError(problem)  # so that it is recorded as bad
        captions.cover_photo(cam_id, name)

    wanted = store.download_list(group)
    _, missing = captions.cover_cameras(wanted, say, cover, record)
    if missing:
        raise RuntimeError(f"{missing} photos to cover are not downloaded")
    bad = store.bad_photos()
    before = {cam_id: {name: why for name, why in bad.get(cam_id, {}).items() if name not in found.get(cam_id, {})}
              for cam_id in wanted}
    return dict(before={cam_id: names for cam_id, names in before.items() if names}, during=found)


def predict(method: report.Method, cams: list[store.CameraRecord]) -> dict[str, list[float]]:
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


def run(group: str, out: Path, frozen: Frozen, say, stamp: dict, cameras: dict | None = None) -> dict:
    """Score the group's cameras with every method, and write RESULT.md and result.json in out.

    Goes on from the steps saved in out. stamp goes into result.json as it is.
    cameras, FREEZE.json's, makes sure that only frozen photos are covered.
    Returns result.json's content.
    """
    rehearsal = group != "final"

    def step(name: str, make):
        path = step_file(out, name)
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

    covered = _cover(group, out, cameras, say)  # every time: it makes only the copies that aren't there
    bad = step("cover", lambda: covered)
    cams = store.records(group)
    seen = dict(fingerprint=finetune.fingerprint(cams),
                cameras=[dict(cam_id=cam.cam_id, huc4=cam.huc4, photos=len(cam.names)) for cam in cams])
    if step("cameras", lambda: seen) != seen:
        raise RuntimeError("the cameras, their photos or their levels have changed since this run was started")

    ships = frozen.decision["ships"]
    predictions = {name: step(f"predictions-{name}", lambda: predict(frozen.methods[name], cams)) for name in METHODS}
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
        cameras=seen["cameras"], bad_photos=bad, summary=summary,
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
                                        frozen.eye_check)
    text = final_report.page(details, sections)
    store.write_json(out / DETAILS, details)
    store.write_atomically(out / PAGE, lambda file: file.write(text.encode()))  # last: with it the run is finished
    say(text)
    return details
