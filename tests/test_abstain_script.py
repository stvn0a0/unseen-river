"""Step 6c, fitting "cannot tell" on practice cameras, with stand-ins for the models."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import test_shortcuts_script as shortcut_tests
from test_shortcuts import project  # noqa: F401  (a fixture)
from test_shortcuts_script import decide, ready  # noqa: F401  (ready is a fixture)
from unseen_river import abstain, lock, small_layer, store

SPEC = importlib.util.spec_from_file_location(
    "abstain_step", Path(__file__).parents[1] / "scripts" / "06c_abstain.py")
step = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(step)


@pytest.fixture
def fitted(ready, monkeypatch):
    """The project of step 6b's tests, with step 6c reading and writing inside it."""
    root, used = ready
    monkeypatch.setattr(store, "ROOT", root)
    # The copy of step 6b that "ready" has already pointed at the made-up project.
    monkeypatch.setattr(step, "shortcut_step", shortcut_tests.step)
    run = root / "data" / "runs" / "tune" / "best-seed1"
    run.mkdir(parents=True)
    store.write_json(run / "run.json", dict(epoch=1))
    (run / "epoch-1.safetensors").write_bytes(b"weights")
    return root, used


def saved_rule(root):
    return store.read_json(root / "rules" / "abstain.json", None)


@pytest.mark.parametrize("ships", ["small_layer", "finetuned"])
def test_the_rule_is_fitted_on_practice_cameras_for_the_model_that_ships(fitted, capsys, ships):
    root, used = fitted
    decide(root, ships)
    step.main([])
    assert used[0][0] == ships
    rule = saved_rule(root)
    # Six cameras of 8 photos at 8 levels, and a model that puts every pair in order.
    assert (rule["cameras"], rule["pairs"]) == (6, 6 * 28)
    assert (rule["answered"], rule["accuracy"], rule["reached"]) == (1.0, 1.0, True)
    assert (rule["target"], rule["floor"]) == (0.8, 0.2)
    assert rule["model"].startswith(f"{ships}:")
    judge = abstain.load_rule(rule["model"], root / "rules" / "abstain.json")
    assert judge(2.0, 1.0)[0] == "first"
    printed = capsys.readouterr().out
    assert "90 to 100%" in printed and "answers 100" in printed


def test_it_says_when_equal_scores_leave_less_than_the_floor_answered(fitted, monkeypatch, capsys):
    root, _ = fitted
    decide(root, "small_layer")
    # Only two of the six cameras have any gaps, on 7 of their 28 pairs, and all of those are right.
    monkeypatch.setattr(small_layer.SmallLayer, "predict",
                        lambda self, cam: (cam.levels == 7) * (1.0 if cam.cam_id in ("p0", "p1") else 0.0))
    step.main([])
    rule = saved_rule(root)
    assert (rule["answered"], rule["accuracy"]) == (pytest.approx(1 / 12), 1.0)
    printed = capsys.readouterr().out
    assert "Equal scores leave less than 20 of 100 pairs to answer" in printed
    assert "nearest" not in printed


def test_the_same_inputs_give_the_same_bytes(fitted):
    root, _ = fitted
    decide(root, "small_layer")
    step.main([])
    first = (root / "rules" / "abstain.json").read_bytes()
    step.main([])
    assert (root / "rules" / "abstain.json").read_bytes() == first


def test_a_decision_made_from_other_inputs_is_refused(fitted):
    root, used = fitted
    decide(root, "small_layer")
    shortcut_tests.CAMERAS.practice[0].levels[0] += 1
    with pytest.raises(SystemExit, match="06_tune.py again"):
        step.main([])
    assert used == [] and saved_rule(root) is None


def test_a_changed_locked_file_stops_the_fit(fitted):
    root, used = fitted
    decide(root, "small_layer")
    (root / lock.LOCKED[0]).write_text("changed\n")
    with pytest.raises(lock.LockBroken):
        step.main([])
    assert used == [] and saved_rule(root) is None


def test_the_table_groups_pairs_by_the_probability_they_were_given():
    prob = np.array([0.5, 0.55, 0.85, 0.85, 1.0])
    right = np.array([0.5, 1, 1, 0, 1])
    table = step.calibration_table(prob, right, np.array([1.0, 1, 1, 3, 1]))
    assert "| 50 to 60% | 2 | 52% | 75% |" in table
    assert "| 60 to 70% | 0 | | |" in table
    assert "| 80 to 90% | 2 | 85% | 25% |" in table
    assert "| 90 to 100% | 1 | 100% | 100% |" in table
