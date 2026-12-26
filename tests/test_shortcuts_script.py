"""Step 6b, the shortcut checks on practice cameras, with stand-ins for the models."""

import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from test_shortcuts import camera, project  # noqa: F401  (project is a fixture)
from unseen_river import finetune, lock, report, shortcuts, small_layer, store

SPEC = importlib.util.spec_from_file_location(
    "shortcut_step", Path(__file__).parents[1] / "scripts" / "06b_shortcuts.py")
step = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(step)

SETTINGS = dict(backbone="siglip2", size=224, penalty=3)


@pytest.fixture
def ready(project, monkeypatch):
    """Six practice cameras with both copies of their photos, and results of steps 5 and 6."""
    cams = [camera(f"p{n}", levels=np.arange(8), huc4=f"02{n:02}") for n in range(6)]
    for cam in cams:
        for name in cam.names:
            for masked in (True, False):
                path = store.photo_path(cam.cam_id, name, masked)
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 9)).save(path, "JPEG")
    used = []

    class SmallLayer:
        def __init__(self, **settings):
            used.append(("small_layer", settings))

        def fit(self, train):
            used.append(("fit", train))

        def predict(self, cam, masked=True):
            return cam.levels

    class FineTuned:
        def __init__(self, checkpoint):
            used.append(("finetuned", checkpoint))

        def predict(self, cam, masked=True):
            return cam.levels

    train = [camera("tr", levels=np.arange(8))]

    def load():
        step.simple_step.lock.check(step.simple_step.ROOT)
        return train, cams

    monkeypatch.setattr(small_layer, "SmallLayer", SmallLayer)
    monkeypatch.setattr(finetune, "FineTuned", FineTuned)
    monkeypatch.setattr(shortcuts, "snowy", lambda cam, threshold=0.0, device="cuda": np.zeros(len(cam.names), bool))
    monkeypatch.setattr(shortcuts, "view_change", lambda cam: "not moved")
    monkeypatch.setattr(report, "basin_range", functools.partial(report.basin_range, draws=200))
    monkeypatch.setattr(step, "RESULTS", project / "results")
    monkeypatch.setattr(step.simple_step, "ROOT", project)
    monkeypatch.setattr(step.simple_step, "load", load)
    for name in lock.LOCKED:
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text(f"{name}\n")
    lock.write(project)
    store.write_json(project / "results" / "simple.json", dict(settings=SETTINGS))
    used_by = SimpleNamespace(train=train, practice=cams)
    monkeypatch.setitem(globals(), "CAMERAS", used_by)
    return project, used


def decide(root, ships):
    inputs = step.tune.decision_inputs(root / "results" / "simple.json", CAMERAS.train, CAMERAS.practice)
    store.write_json(root / "results" / "decision.json",
                     dict(ships=ships, run="data/runs/tune/best-seed1", inputs=inputs))


def written(root):
    return (root / "results" / "shortcuts.md").read_text(encoding="utf-8")


def test_the_small_layer_is_fitted_on_training_cameras_if_it_ships(ready):
    root, used = ready
    decide(root, "small_layer")
    step.main([])
    assert used == [("small_layer", SETTINGS), ("fit", CAMERAS.train)]
    assert "The small layer (siglip2 at 224, penalty 3)" in written(root)
    assert "6 practice cameras" in written(root)
    assert "| all photos | +1.000 [+1.000, +1.000] | 6 |" in written(root)


def test_the_saved_fine_tuned_run_is_used_if_it_ships(ready):
    root, used = ready
    decide(root, "finetuned")
    step.main([])
    assert used == [("finetuned", store.DATA.parent / "data" / "runs" / "tune" / "best-seed1")]
    assert "The fine-tuned model (data/runs/tune/best-seed1)" in written(root)


def test_without_a_decision_nothing_is_scored(ready):
    root, used = ready
    with pytest.raises(SystemExit, match="06_tune.py first"):
        step.main([])
    assert used == [] and not (root / "results" / "shortcuts.md").exists()


def test_a_changed_locked_file_stops_the_checks(ready):
    root, used = ready
    decide(root, "small_layer")
    (root / lock.LOCKED[0]).write_text("changed\n")
    with pytest.raises(lock.LockBroken):
        step.main([])
    assert used == []


def test_missing_originals_are_said_before_anything_is_fitted(ready):
    root, used = ready
    decide(root, "small_layer")
    store.photo_path("p3", "0.jpg", masked=False).unlink()
    with pytest.raises(SystemExit, match="1 practice photo has no original"):
        step.main([])
    assert used == []


def other_settings(root):
    store.write_json(root / "results" / "simple.json", dict(settings=SETTINGS | dict(penalty=10)))


def other_practice_level(root):
    CAMERAS.practice[0].levels[0] += 1


def other_training_level(root):
    CAMERAS.train[0].levels[0] += 1


def no_record_of_inputs(root):
    store.write_json(root / "results" / "decision.json", dict(ships="small_layer", run="x"))


@pytest.mark.parametrize("change", [other_settings, other_practice_level, other_training_level, no_record_of_inputs])
def test_a_decision_made_from_other_inputs_is_refused(ready, change):
    root, used = ready
    decide(root, "small_layer")
    change(root)
    with pytest.raises(SystemExit, match="does not belong to the current.*06_tune.py again"):
        step.main([])
    assert used == [] and not (root / "results" / "shortcuts.md").exists()


def test_the_eye_check_of_the_snow_flag_is_reported(ready):
    root, _ = ready
    decide(root, "small_layer")
    step.main([])
    assert "Snow flag checked by eye: not checked yet." in written(root)
    store.write_json(root / "results" / "snow_check.json", dict(right=93, shown=100, threshold=0.0))
    step.main([])
    assert "Snow flag checked by eye: 93 of 100 right, which passes." in written(root)


@pytest.mark.parametrize("content, message", [
    ('{"right": 93, "shown": 100, "treshold": 0.0}', "missing threshold.*unknown treshold"),
    ('{"right": 93, "threshold": 0.0}', "missing shown"),
    ('{"right": 93, "shown": 100, "threshold": 0.0', "not valid JSON"),
    ('[93, 100, 0.0]', "must hold"),
    ('{"right": "93", "shown": 100, "threshold": 0.0}', "whole numbers"),
    ('{"right": 101, "shown": 100, "threshold": 0.0}', "whole numbers"),
    ('{"right": 93, "shown": 930, "threshold": 0.0}', "whole numbers"),
    ('{"right": 0, "shown": 0, "threshold": 0.0}', "whole numbers"),
    ('{"right": 93, "shown": 100, "threshold": null}', "threshold must be a number"),
])
def test_a_bad_snow_check_stops_the_run_before_any_scoring(ready, content, message):
    root, used = ready
    decide(root, "small_layer")
    (root / "results" / "snow_check.json").write_text(content)
    with pytest.raises(SystemExit, match=f"snow_check.json.*{message}"):
        step.main([])
    assert used == [] and not (root / "results" / "shortcuts.md").exists()
