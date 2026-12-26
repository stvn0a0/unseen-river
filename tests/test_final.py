"""The one-time final test, on a made-up project in a temporary folder with small stand-in models.

The project is built once with the real scripts for steps 5, 6c, 6d, the
rehearsal and the freeze, and copied for each test.
"""

import functools
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unseen_river import (baselines, captions, environment, final, final_report, finetune, freeze, lock, ready,
                          rehearsal, report, shortcuts, small_layer, store)
from unseen_river.verdict import Gain

SCRIPTS = Path(__file__).parents[1] / "scripts"


def script(file):
    spec = importlib.util.spec_from_file_location(file.removesuffix(".py").lstrip("0123456789_"), SCRIPTS / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


practice_step, abstain_step, fit_step, freeze_step, step = map(
    script, ("05_practice.py", "06c_abstain.py", "06d_fit.py", "freeze.py", "07_final_test.py"))

GROUPS = dict(train=[f"tr{n}" for n in range(6)], practice=[f"pr{n}" for n in range(6)],
              final=[f"fi{n}" for n in range(8)], dropped=[])
# Of the final cameras, fi6 has only bad photos and fi7 a river that never moves.
SCORED = 6
PHOTOS = 16
RUN = "data/runs/tune/best-seed1"
STATES = ("NY", "TX", "CA", "OH")


# Stand-ins. A photo's level is shown by the brightness of a patch in its top left corner.

def patch(image):
    return np.asarray(image, dtype=float)[2:14, 2:14].mean() / 255


def color(image, channel):
    return np.asarray(image, dtype=float)[..., channel].mean() / 255


asked = []  # (what, camera), for each camera a stand-in scored


class FineTuned:
    def __init__(self, checkpoint):
        assert finetune.saved_weights(checkpoint).read_bytes() == b"weights"

    def predict(self, cam, masked=True):
        asked.append(("finetuned" if masked else "left in", cam.cam_id))
        return np.array([patch(store.open_photo(cam.cam_id, name, masked)) for name in cam.names])


class Segmenter:
    name, revision = "made-up/water", "1"

    def __call__(self, image):
        return color(image, 2)


def embed_text(sentences):
    return np.array([[0, 1], [1, 0]], np.float32)  # snowy if greener than it is red


def model_files():
    return {path.name: lock.checksum(path) for path in (store.DATA / "models").iterdir()}


def embed(backbone, size, images, device):
    return np.array([[0.4 * patch(image) + 0.6 * color(image, 0), color(image, 1)] for image in images], np.float32)


def stand_ins(monkeypatch, root):
    monkeypatch.setattr(store, "ROOT", root)
    monkeypatch.setattr(store, "DATA", root / "data")
    monkeypatch.setattr(store, "SPLIT", root / "rules" / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    monkeypatch.setattr(finetune, "FineTuned", FineTuned)
    monkeypatch.setattr(baselines, "BeitSegmenter", Segmenter)
    monkeypatch.setattr(baselines, "check_card", lambda: None)
    monkeypatch.setattr(small_layer, "_embed", embed)
    monkeypatch.setattr(captions, "find_text", lambda image: [(80, 50, 90, 60)])
    monkeypatch.setattr(shortcuts, "_embed_text", embed_text)
    monkeypatch.setattr(environment, "driver", lambda: "1.0")
    monkeypatch.setattr(environment, "model_files", model_files)
    monkeypatch.setattr(shortcuts, "view_change", lambda cam: "moved" if cam.cam_id.endswith("0") else "not moved")
    monkeypatch.setattr(report, "LABELED_PHOTOS", 8)
    monkeypatch.setattr(report, "basin_range", functools.partial(report.basin_range, draws=200))
    for used in (abstain_step.shortcut_step, fit_step.shortcut_step):
        monkeypatch.setattr(used, "RESULTS", root / "results" / "practice")
        monkeypatch.setattr(used.simple_step, "ROOT", root)
    monkeypatch.setattr(practice_step, "ROOT", root)
    asked.clear()


# The project

def git(root, *command):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", *command],
                          capture_output=True, text=True, check=True).stdout


def write_photos(root):
    """The original photos and the levels of every camera."""
    random = np.random.default_rng(5)
    split, sites = dict(GROUPS, cameras={}), []
    for number, cam_id in enumerate(GROUPS["train"] + GROUPS["practice"] + GROUPS["final"]):
        split["cameras"][cam_id] = dict(site=f"s-{cam_id}", huc4=f"{number:04}", state=STATES[number % 4])
        sites.append(dict(site=f"s-{cam_id}", lat=40.0 + number / 10, lon=-90.0, tidal=number % 5 == 0))
        samples = []
        for n in range(PHOTOS):
            level = float(random.uniform(0, 4))
            pixels = np.full((64, 96, 3), random.integers(0, 256, 3), dtype=np.uint8)
            pixels[:20, :20] = round(level * 60)
            path = store.photo_path(cam_id, f"{cam_id}-{n}.jpg", masked=False)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(path, "JPEG", quality=95)
            time = (datetime(2026, 3, 1, 18) + timedelta(days=4 * n)).isoformat()
            samples.append(dict(time=time, name=path.name, level=1.0 if cam_id == "fi7" else level))
        store.write_json(store.DATA / "samples" / f"{cam_id}.json", dict(samples=samples, extremes=[]))
    store.write_json(store.DATA / "sites.json", sites)
    store.write_json(store.SPLIT, split)
    store.write_json(store.DATA / "bad_photos.json", {"fi6": {f"fi6-{n}.jpg": "blank" for n in range(PHOTOS)}})


def build(root, ships):
    """Everything up to the committed freeze."""
    for name in ("RULES.md", ".gitignore", "score.py", "verdict.py", "other.py", "07_final_test.py"):
        folder = {"RULES.md": "rules", ".gitignore": ".", "07_final_test.py": "scripts"}.get(name, "src/unseen_river")
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_text("data/\n" if name == ".gitignore" else f"# {name}\n", newline="\n")
    write_photos(root)
    captions.cover_cameras(store.download_list("train") | store.download_list("practice"))
    lock.write(root)
    results = root / "results" / "practice"
    practice_step.run(results / "simple.json")

    run = root / RUN
    run.mkdir(parents=True)
    store.write_json(run / "run.json", dict(epoch=1))
    (run / "epoch-1.safetensors").write_bytes(b"weights")
    train, practice = store.records("train"), store.records("practice")
    scores = report.evaluate({"finetuned": FineTuned(run)}, practice)
    store.write_json(run / "practice_scores.json", dict(scores=store.without_nan(scores.to_dict("records"))))
    low = 0.1 if ships == "finetuned" else -0.1
    inputs = abstain_step.shortcut_step.tune.decision_inputs(results / "simple.json", train, practice)
    store.write_json(results / "decision.json", dict(
        ships=ships, run=RUN, inputs=inputs, gain_over_small=dict(median=0.2, low=low, high=0.3)))
    store.write_json(results / "snow_check.json", dict(right=93, shown=100, threshold=0.0))
    abstain_step.shortcut_step.main([])
    abstain_step.main([])
    fit_step.main([])
    (store.DATA / "models").mkdir()
    (store.DATA / "models" / "water.safetensors").write_bytes(b"water")
    step.main(["--rehearse-fresh"])
    freeze_step.main([])
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "frozen")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """built(ships) is the folder of a frozen project, made the first time it is asked for."""
    @functools.cache
    def make(ships):
        root = tmp_path_factory.mktemp(ships)
        with pytest.MonkeyPatch.context() as monkeypatch:
            stand_ins(monkeypatch, root)
            build(root, ships)
        return root
    return make


@pytest.fixture
def frozen(built, tmp_path, monkeypatch):
    """A frozen project of its own, with the fine-tuned model shipping."""
    return copy(built, "finetuned", tmp_path, monkeypatch)


def copy(built, ships, tmp_path, monkeypatch):
    root = tmp_path / "project"
    shutil.copytree(built(ships), root)
    stand_ins(monkeypatch, root)
    return root


def files(root, but=()):
    """The bytes of every file outside .git."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*")
            if path.is_file() and path.relative_to(root).parts[0] not in (".git", *but)}


def outcome(root):
    """What a run wrote, but for the time in STARTED.txt."""
    return {name: content for name, content in files(root / "results" / "final").items() if name != "STARTED.txt"}


def result(root, folder="results/final"):
    return json.loads((root / folder / "result.json").read_bytes())


def page(root, folder="results/final"):
    return (root / folder / "RESULT.md").read_text(encoding="utf-8")


def unlocked(root):
    """Which camera each stand-in scored, for final cameras only: the trial before a start uses a practice one."""
    return [entry for entry in asked if entry[1] in GROUPS["final"]]


def refused(root, arguments, message):
    """Running with these arguments stops with the message, having unlocked and written nothing."""
    before = files(root)
    with pytest.raises(SystemExit) as stopped:
        step.main(arguments)
    assert message in str(stopped.value) and "Nothing was unlocked or written" in str(stopped.value)
    assert store._final_unlocked is False and files(root) == before


# The guard

def test_only_the_final_test_opens_the_guard_and_the_game_after_it():
    repo = Path(__file__).parents[1]
    using = {path.relative_to(repo).as_posix(): path.read_text(encoding="utf-8").count("unlock_final")
             for folder in ("src", "scripts") for path in (repo / folder).rglob("*.py")}
    assert {name: count for name, count in using.items() if count} == {
        "src/unseen_river/store.py": 2, "scripts/07_final_test.py": 1,  # its definition and a mention; the call
        "src/unseen_river/game_pairs.py": 1}  # open_final_cameras, which refuses while there is no result
    assert [path.name for folder in ("src", "scripts") for path in (repo / folder).rglob("*.py")
            if "_final_unlocked" in path.read_text(encoding="utf-8")] == ["store.py"]


def test_the_final_test_is_marked_as_started_before_the_guard_opens(frozen, monkeypatch):
    def unlock():
        started = (frozen / "results" / "final" / "STARTED.txt").read_text().splitlines()
        assert [line.split()[0] for line in started] == ["started", "commit", "freeze"]
        assert started[1].split()[1] == git(frozen, "rev-parse", "HEAD").strip()
        assert len(started) == 3 and started[2].split()[1] == lock.checksum(frozen / "rules" / "FREEZE.txt")
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "unlock_final", unlock)
    with pytest.raises(KeyboardInterrupt):
        step.main([])
    assert not (frozen / "data" / "photos" / "masked" / "fi0").exists()


@pytest.mark.parametrize("arguments", [["--rehearse", "--resume"], ["--rehearse", "--rehearse-fresh"], ["--res"], ["--size", "448"], ["x"]])
def test_there_are_no_other_options(frozen, arguments, capsys):
    before = files(frozen)
    with pytest.raises(SystemExit):
        step.main(arguments)
    assert store._final_unlocked is False and files(frozen) == before


# What has to be so before a run starts

def write(name, text="changed\n"):
    def change(root, monkeypatch):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return change


def remove(name):
    return lambda root, monkeypatch: (root / name).unlink()


def commit(change):
    """The change, committed, so that the working tree is clean again."""
    def committed(root, monkeypatch):
        change(root, monkeypatch)
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "change")
    return committed


def untracked(name):
    """The file is taken out of git and ignored, so git status says nothing about it."""
    def change(root, monkeypatch):
        git(root, "rm", "-q", "--cached", name)
        (root / ".gitignore").write_text(f"data/\n{name}\n")
        git(root, "add", ".gitignore")
        git(root, "commit", "-q", "-m", "change")
    return change


def busy_card(root, monkeypatch):
    def check():
        raise baselines.CardBusy("less than 12 GB free")
    monkeypatch.setattr(baselines, "check_card", check)


def broken_models(root, monkeypatch):
    def load(checkpoint):
        raise OSError("weights not on this computer")
    monkeypatch.setattr(finetune, "FineTuned", load)


NOT_READY = {
    "rules changed": (commit(write("rules/RULES.md")), "rules/RULES.md has changed"),
    "split changed": (commit(write("rules/split.json", "{}")), "rules/split.json has changed"),
    "no lock": (commit(remove("rules/LOCK.txt")), "rules/LOCK.txt is missing"),
    "no freeze": (commit(remove("rules/FREEZE.txt")), "rules/FREEZE.txt is missing"),
    "code changed": (commit(write("src/unseen_river/other.py")), "src/unseen_river/other.py has changed"),
    "code added": (commit(write("src/unseen_river/more.py")), "does not list exactly"),
    "script changed": (commit(write("scripts/07_final_test.py")), "scripts/07_final_test.py has changed"),
    "weights changed": (write(f"{RUN}/epoch-1.safetensors"), "epoch-1.safetensors has changed"),
    "run changed": (write(f"{RUN}/run.json", '{"epoch": 1, "more": 2}'), "run.json has changed"),
    "small layer changed": (write("data/fitted/small_layer.npz"), "small_layer.npz has changed"),
    "season missing": (remove("data/fitted/season.npz"), "season.npz is missing"),
    "sentences changed": (lambda root, _: shortcuts.snow_text_file().write_bytes(b"x"), "snow-64.npz has changed"),
    "cutoff changed": (commit(write("rules/abstain.json", "{}")), "rules/abstain.json has changed"),
    "simple results changed": (commit(write("results/practice/simple.json", "{}")), "simple.json has changed"),
    "decision gone": (commit(remove("results/practice/decision.json")), "decision.json"),
    "change not committed": (write("README.md"), "README.md"),
    "change staged": (lambda root, _: (write("notes.md")(root, _), git(root, "add", "notes.md")), "notes.md"),
    "leftovers": (write("results/final/steps/cover.json"), "results/final"),
    "cutoff not committed": (untracked("rules/abstain.json"), "rules/abstain.json is not committed"),
    "decision not committed": (untracked("results/practice/decision.json"), "decision.json is not committed"),
    "freeze not committed": (untracked("rules/FREEZE.txt"), "rules/FREEZE.txt is not committed"),
    "card busy": (busy_card, "less than 12 GB free"),
    "photo not downloaded": (remove("data/photos/original/fi1/fi1-3.jpg"), "1 final photo"),
    "models do not load": (broken_models, "weights not on this computer"),
}


@pytest.mark.parametrize("change, message", NOT_READY.values(), ids=NOT_READY)
def test_a_run_that_is_not_ready_unlocks_and_writes_nothing(frozen, monkeypatch, change, message):
    change(frozen, monkeypatch)
    refused(frozen, [], message)


def test_it_runs_once(frozen):
    step.main([])
    store._final_unlocked = False
    refused(frozen, [], "finished")
    refused(frozen, ["--resume"], "finished")
    git(frozen, "add", "-A")
    git(frozen, "commit", "-q", "-m", "result")
    refused(frozen, [], "finished")
    refused(frozen, ["--resume"], "finished")


# Going on after a crash

class Killed(BaseException):
    pass


def crash_at(monkeypatch, name, before):
    """Die when the file of this name is written: just before it is there, or just after."""
    real = store.write_atomically

    def write(path, fill):
        if path.name == name and before:
            raise Killed
        real(path, fill)
        if path.name == name:
            raise Killed

    monkeypatch.setattr(store, "write_atomically", write)


def crashed(root, monkeypatch, name="predictions-water.json", before=True):
    with monkeypatch.context() as patched:
        crash_at(patched, name, before)
        with pytest.raises(Killed):
            step.main([])
    store._final_unlocked = False
    asked.clear()


@pytest.fixture(scope="module")
def unbroken(built, tmp_path_factory):
    """What a run that nothing stops writes, and the cameras its stand-ins scored."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        root = copy(built, "finetuned", tmp_path_factory.mktemp("unbroken"), monkeypatch)
        step.main([])
        return outcome(root), unlocked(root)


DONE = [name for name in final.STEPS if name != final.UNREADABLE]  # that one is there only if a photo is unreadable
WRITTEN = [*(f"{name}.json" for name in DONE), "result.json", "STARTED.txt"]


def test_every_step_is_saved(unbroken):
    assert sorted(unbroken[0]) == sorted(
        [*(f"steps/{name}.json" for name in DONE), "result.json", "RESULT.md"])


@pytest.mark.parametrize("before", [True, False], ids=["before", "after"])
@pytest.mark.parametrize("name", WRITTEN)
def test_a_crash_at_any_file_is_made_good_by_resume(frozen, monkeypatch, unbroken, name, before):
    crashed(frozen, monkeypatch, name, before)
    if name == "STARTED.txt" and before:  # nothing was started, so it is a first run still
        refused(frozen, ["--resume"], "STARTED.txt is missing")
        step.main([])
    else:
        refused(frozen, [], "--resume")
        step.main(["--resume"])
    assert outcome(frozen) == unbroken[0]


def test_a_crash_just_before_the_page_is_made_good_by_resume(frozen, monkeypatch, unbroken):
    crashed(frozen, monkeypatch, "RESULT.md")
    step.main(["--resume"])
    assert outcome(frozen) == unbroken[0]


def test_a_crash_while_covering_photos_is_made_good_by_resume(frozen, monkeypatch, unbroken):
    crashed(frozen, monkeypatch, "fi2-5.jpg")
    step.main(["--resume"])
    assert outcome(frozen) == unbroken[0]


def test_finished_steps_are_not_done_again(frozen, monkeypatch, unbroken):
    crashed(frozen, monkeypatch, "shortcuts.json")
    steps = frozen / "results" / "final" / "steps"
    before = {path.name: path.stat().st_mtime_ns for path in steps.iterdir()}
    step.main(["--resume"])
    assert ("finetuned", "fi0") in unbroken[1]
    # A camera with snowy photos is scored anew without them; any other as saved.
    tags = json.loads((steps / "shortcuts.json").read_bytes())["result"]["tags"]
    assert [what for what, _ in unlocked(frozen)].count("finetuned") == sum(0 < tag["snowy"] < tag["photos"]
                                                                          for tag in tags)
    assert before.items() <= {path.name: path.stat().st_mtime_ns for path in steps.iterdir()}.items()


def test_a_crash_in_the_report_loses_no_scores(frozen, monkeypatch, unbroken):
    with monkeypatch.context() as patched:
        patched.setattr(final_report, "page", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            step.main([])
    asked.clear()
    store._final_unlocked = False
    step.main(["--resume"])
    assert unlocked(frozen) == [] and outcome(frozen) == unbroken[0]


NOT_RESUMABLE = {
    "change not committed": (write("README.md"), "README.md"),
    "a file that is not the run's": (write("results/final/notes.txt"), "results/final/notes.txt"),
    "rules changed": (write("rules/RULES.md"), "rules/RULES.md has changed"),
    "code changed": (write("src/unseen_river/other.py"), "other.py has changed"),
    "started garbled": (write("results/final/STARTED.txt", "yes\n"), "STARTED.txt"),
    "other freeze": (lambda root, _: (root / "results/final/STARTED.txt").write_text(
        f"started 2026-01-01T00:00:00Z\ncommit {git(root, 'rev-parse', 'HEAD').strip()}\nfreeze abc\n"), "rules/fixes.json"),
    "card busy": (busy_card, "less than 12 GB free"),
}


@pytest.mark.parametrize("change, message", NOT_RESUMABLE.values(), ids=NOT_RESUMABLE)
def test_resume_refuses_anything_but_the_same_run(frozen, monkeypatch, change, message):
    crashed(frozen, monkeypatch)
    change(frozen, monkeypatch)
    refused(frozen, ["--resume"], message)


def test_a_harmless_commit_during_a_stopped_run_changes_nothing(frozen, monkeypatch, unbroken):
    crashed(frozen, monkeypatch)
    first = head(frozen)
    started = frozen / "results" / "final" / "STARTED.txt"
    before = started.read_text()
    commit(write("exercises/one.md"))(frozen, monkeypatch)  # with what the run has saved so far
    assert head(frozen) != first and "results/final/steps/cover.json" in git(frozen, "ls-files")
    step.main(["--resume"])
    assert outcome(frozen) == unbroken[0] and started.read_text() == before
    found, text = result(frozen), page(frozen)
    assert [version["commit"] for version in found["versions"]] == [first] and found["fixes"] == []
    assert "bug" not in text and "fixed during the run" not in text


def test_a_harmless_commit_before_the_page_is_written_changes_nothing(frozen, monkeypatch, unbroken):
    crashed(frozen, monkeypatch, "RESULT.md")
    commit(write("README.md"))(frozen, monkeypatch)
    step.main(["--resume"])
    assert outcome(frozen) == unbroken[0]


def test_a_harmless_commit_does_not_let_a_finished_run_go_on(frozen):
    step.main([])
    store._final_unlocked = False
    commit(lambda *_: None)(frozen, None)
    commit(remove("results/final/RESULT.md"))(frozen, None)
    refused(frozen, ["--resume"], "the final test has finished")


def test_a_fix_after_a_harmless_commit_still_needs_its_reason(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    first = head(frozen)
    commit(write("README.md"))(frozen, monkeypatch)
    with pytest.raises(SystemExit, match="rules/fixes.json"):
        fix(frozen, False)
    freeze_by_hand(frozen)
    refused(frozen, ["--resume"], first)
    store.write_json(frozen / "rules" / "fixes.json", {first: "A made-up bug."})
    git(frozen, "add", "rules")
    git(frozen, "commit", "-q", "-m", "reason")
    step.main(["--resume"])
    [found] = result(frozen)["fixes"]
    assert (found["stopped"], found["fixed"], found["reason"]) == (first, head(frozen), "A made-up bug.")
    assert "A bug in the code stopped the run" in page(frozen)


def test_resume_needs_a_started_run(frozen):
    refused(frozen, ["--resume"], "STARTED.txt is missing")


def test_resume_stops_if_the_levels_have_changed_since(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    set_levels(lambda level, n: level + 1)
    refused(frozen, ["--resume"], "fi0's samples")


# The result

def set_levels(change):
    """Gives the final cameras that have a score other levels: change(level, photo number)."""
    for cam_id in GROUPS["final"][:SCORED]:
        path = store.DATA / "samples" / f"{cam_id}.json"
        saved = store.read_json(path, None)
        for n, photo in enumerate(saved["samples"]):
            photo["level"] = change(photo["level"], n)
        store.write_json(path, saved)


def freeze_again(root):
    remove("rules/FREEZE.txt")(root, None)
    freeze_step.main([])
    git(root, "commit", "-aqm", "frozen again")


def test_strong(frozen, capsys):
    step.main([])
    assert page(frozen).splitlines()[0] == "# It can, more often than not"
    found = result(frozen)
    assert (found["verdict"], found["as_good_as_the_model"], found["ships"]) == ("STRONG", [], "finetuned")
    assert found["summary"]["close_date"]["finetuned"]["median"] > 0.9
    assert "REHEARSAL" not in page(frozen) + capsys.readouterr().out


def test_modest_when_water_amount_does_as_well(frozen, monkeypatch):
    monkeypatch.setattr(Segmenter, "__call__", lambda self, image: patch(image))
    step.main([])
    lines = page(frozen).splitlines()
    assert lines[0].startswith("The amount of water in the picture does as well as the model")
    assert lines[2] == "# A little, and here's where"
    assert (result(frozen)["verdict"], result(frozen)["as_good_as_the_model"]) == ("MODEST", ["water"])


def test_a_method_does_as_well_unless_the_whole_range_of_the_gain_is_above_0():
    gains = dict(brightness=Gain(0.2, 0.0, 0.3), water=Gain(0.2, 0.01, 0.3), season=Gain(0.2, -0.1, 0.3))
    assert final.as_good_as_the_model(gains) == ["brightness"]
    assert final.as_good_as_the_model(gains | dict(water=Gain(0.2, -0.01, 0.3))) == ["brightness", "water"]


def test_weak_when_the_model_reads_nothing(frozen):
    random = np.random.default_rng(0)
    set_levels(lambda level, n: float(random.uniform(0, 4)))
    freeze_again(frozen)
    step.main([])
    lines = page(frozen).splitlines()
    assert "Brightness and color" in lines[0] and "amount of water" in lines[0] and "do as well" in lines[0]
    assert lines[2] == "# Not yet, and here's what fooled it"
    assert result(frozen)["verdict"] == "WEAK"


def test_the_page_holds_everything_it_must(frozen):
    step.main([])
    text = page(frozen)
    for method in final.METHODS:
        assert f"| {final_report.NAMES[method]} | " in text
    for part in ("All three endings would have been published", "fine-tuned model shipped", "of 100",
                 "8 cameras in 8 river basins", "6 of them have a close-date score", "1 has no usable photo",
                 "too few cameras to mean much", "## Tidal", "## View shift", "## Level change", "## Region",
                 "## Snow and ice", "## Captions", "left in minus painted over", "fewer photos",
                 "failure photos come later, after the game pairs are played", "practice cameras",
                 "The model puts", "Snow flag checked by eye: 93 of 100 right, which passes.",
                 "16 photos were left out as bad before the run, and 0 became unreadable during it"):
        assert part in text, part
    assert "fi0" not in text  # no camera is singled out
    assert "nan" not in text.lower()


def test_cameras_without_a_score_are_explained_only_if_there_are_any(frozen):
    step.main([])
    details, said = result(frozen), "fewer than 10 pairs with different water levels"
    assert said in final_report.page(details, "")
    scored = {row["cam_id"] for row in details["scores"] if row["close_date"] is not None}
    details["cameras"] = [cam for cam in details["cameras"] if cam["cam_id"] in scored]
    text = final_report.page(details, "")
    assert said not in text and "The others" not in text and "6 an all-pairs score. 0 have no usable photo." in text
    for row in details["scores"]:
        if row["cam_id"] == min(scored):
            row["close_date"] = None  # and still an all-pairs score
    assert said in final_report.page(details, "")


@pytest.mark.parametrize("ships", ["finetuned", "small_layer"])
def test_the_page_says_that_the_deciding_gain_is_over_three_runs(built, tmp_path, monkeypatch, ships):
    root = copy(built, ships, tmp_path, monkeypatch)
    step.main(["--rehearse"])
    text = (root / "data" / "rehearsal" / "quick" / "RESULT.md").read_text(encoding="utf-8")
    assert ("fine-tuned model shipped" in text) == (ships == "finetuned")
    assert ("averages the fine-tuned model's score on each camera over three training runs. The fine-tuned model "
            "tested here is the one with random seed 1, named in advance and not picked as the best of the three."
            ) in text


def test_the_scores_are_the_ones_the_scoring_code_gives(frozen):
    step.main([])
    found = result(frozen)
    cams = store.records("final")
    again = report.evaluate({"finetuned": FineTuned(frozen / RUN), "season": fitted_season(frozen)}, cams)
    saved = {(row["cam_id"], row["method"]): row for row in found["scores"]}
    assert len(saved) == 8 * 6
    for row in again.to_dict("records"):
        for column in ("all_pairs", "close_date"):
            assert saved[row["cam_id"], row["method"]][column] == store.without_nan(row[column])
    assert saved["fi6", "finetuned"]["close_date"] is None and saved["fi7", "season"]["all_pairs"] is None
    for column in ("all_pairs", "close_date"):
        assert set(found["gains"][column]) == {"season", "season_near", "brightness", "water", "small_layer"}
        assert found["summary"][column]["season"]["cameras"] == SCORED
        assert found["own_camera"]["summary"][column]["cameras"] <= SCORED


def fitted_season(root):
    method = baselines.Season()
    method.fit(store.records("train"))
    return method


def test_cannot_tell_uses_the_saved_rule_as_it_is(frozen):
    rule = (frozen / "rules" / "abstain.json").read_bytes()
    step.main([])
    found = result(frozen)["cannot_tell"]
    assert (frozen / "rules" / "abstain.json").read_bytes() == rule
    assert found["cameras"] == SCORED and 0 < found["answered"] <= 1 and found["accuracy"] > 0.9
    saved = json.loads(rule)
    assert found["practice"] == {key: saved[key] for key in ("answered", "accuracy", "cameras")}


def test_the_small_layer_can_be_the_model(built, tmp_path, monkeypatch):
    root = copy(built, "small_layer", tmp_path, monkeypatch)
    step.main([])
    found = result(root)
    assert found["ships"] == "small_layer" and "finetuned" in found["gains"]["close_date"]
    assert "small trained layer shipped" in page(root) and "didn't help" in page(root)
    assert set(found["summary"]["all_pairs"]) == set(final.METHODS)


# The rehearsals

MODES = {"--rehearse": "data/rehearsal/quick", "--rehearse-fresh": "data/rehearsal/fresh"}


@pytest.mark.parametrize("mode", MODES)
def test_a_rehearsal_uses_practice_cameras_and_says_so_everywhere(frozen, capsys, mode):
    shutil.rmtree(frozen / "data" / "rehearsal")
    before = files(frozen, but=["data"])
    for _ in range(2):
        step.main([mode])
        assert store._final_unlocked is False and files(frozen, but=["data"]) == before
    printed = capsys.readouterr().out.splitlines()
    assert printed and all(line.startswith("REHEARSAL") for line in printed)
    folder = frozen / MODES[mode]
    assert page(frozen, folder).startswith("REHEARSAL on practice cameras")
    for path in [folder / "result.json", *(folder / "steps").iterdir()]:
        assert json.loads(path.read_bytes())["rehearsal"] is True, path
    assert {row["cam_id"] for row in result(frozen, folder)["scores"]} == set(GROUPS["practice"])
    assert not (frozen / "data" / "photos" / "masked" / "fi0").exists()


def test_a_rehearsal_may_come_after_a_final_test_that_was_started(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    step.main(["--rehearse"])
    assert store._final_unlocked is False


def nudge(root, name, *keys, by=1e-6):
    path = root / name
    saved = json.loads(path.read_bytes())
    place = functools.reduce(lambda found, key: found[key], keys[:-1], saved)
    place[keys[-1]] += by
    store.write_json(path, saved)


@pytest.mark.parametrize("name, keys, said", [
    ("results/practice/simple.json", ("cameras", 0, "close_date"), "season: 1 number differs, by up to 1e-06"),
    ("results/practice/simple.json", ("summary", "all_pairs", "water", "high"), "water: 1 number"),
    ("results/practice/simple.json", ("own_camera", "cameras", 0, "all_pairs"), "own_camera: 1 number"),
    (f"{RUN}/practice_scores.json", ("scores", 3, "all_pairs"), "finetuned: 1 number"),
    ("rules/abstain.json", ("accuracy",), "cannot tell: 1 number"),
    ("results/practice/shortcuts.json", ("scores", 7, "all_pairs"), "shortcut checks, captions left in: 1 number"),
    ("results/practice/shortcuts.json", ("scores", 0, "close_date"), "shortcut checks, painted over: 1 number"),
    ("results/practice/shortcuts.json", ("tags", 0, "snowy"), "shortcut checks, tags: 1 number"),
])
def test_a_rehearsal_fails_on_any_other_number(frozen, name, keys, said):
    nudge(frozen, name, *keys)
    with pytest.raises(SystemExit, match=f"(?s)REHEARSAL FAILED.*{said}"):
        step.main(["--rehearse"])


def test_a_rehearsal_allows_for_rounding(frozen):
    nudge(frozen, "results/practice/simple.json", "cameras", 0, "close_date", by=1e-11)
    step.main(["--rehearse"])


def test_a_rehearsal_fails_when_a_camera_is_missing(frozen):
    path = frozen / "results" / "practice" / "simple.json"
    saved = json.loads(path.read_bytes())
    del saved["cameras"][0]
    store.write_json(path, saved)
    with pytest.raises(SystemExit, match="(?s)REHEARSAL FAILED.*pr0"):
        step.main(["--rehearse"])


def test_a_fresh_rehearsal_makes_everything_anew_and_leaves_the_caches_alone(frozen, monkeypatch):
    before = files(frozen / "data", but=["rehearsal"])
    looked = []
    monkeypatch.setattr(Segmenter, "__call__", lambda self, image: looked.append(1) or color(image, 2))
    step.main(["--rehearse"])
    assert not looked
    step.main(["--rehearse-fresh"])
    assert len(looked) >= 6 * PHOTOS
    fresh = frozen / "data" / "rehearsal" / "fresh" / "derived"
    assert len(list((fresh / "photos" / "masked" / "pr0").iterdir())) == PHOTOS
    assert (fresh / "photos" / "masked" / captions.VERSION_FILE).read_text() == f"{captions.COVER_VERSION}\n"
    assert files(frozen / "data", but=["rehearsal"]) == before


def test_a_fresh_rehearsal_says_which_method_does_not_repeat_and_by_how_much(frozen, monkeypatch, capsys):
    monkeypatch.setattr(Segmenter, "__call__", lambda self, image: patch(image))
    step.main(["--rehearse"])  # the cached shares hide it
    with pytest.raises(SystemExit, match=r"(?s)REHEARSAL FAILED.*water: \d+ numbers differ, by up to \d"):
        step.main(["--rehearse-fresh"])
    assert not (frozen / "data" / "rehearsal" / "fresh" / "PASSED.json").exists()


def test_a_fresh_rehearsal_fails_if_a_photo_is_covered_differently(frozen):
    path = store.photo_path("pr1", "pr1-2.jpg", masked=True)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="(?s)REHEARSAL FAILED.*1 covered photo.*pr1/pr1-2.jpg"):
        step.main(["--rehearse-fresh"])


@pytest.mark.parametrize("name", [f"{RUN}/practice_scores.json", "results/practice/shortcuts.json"])
def test_a_rehearsal_does_not_begin_without_the_numbers_to_compare_with(frozen, name):
    (frozen / name).unlink()
    with pytest.raises(SystemExit, match=f"not started.*{Path(name).name}"):
        step.main(["--rehearse-fresh"])


def test_odd_photos_go_through_every_model_in_a_fresh_rehearsal(frozen, monkeypatch):
    sizes = set()

    def look(self, image):
        sizes.add(image.size)
        if image.height < 10:
            raise ValueError("too small")
        return color(image, 2)

    monkeypatch.setattr(Segmenter, "__call__", look)
    with pytest.raises(SystemExit, match="(?s)REHEARSAL FAILED on made-up odd photos.*too small"):
        step.main(["--rehearse-fresh"])
    rehearsal_cams = {cam.cam_id: len(cam.names) for cam in rehearsal.odd_cameras(write=False)}
    assert sorted(rehearsal_cams.values()) == [0, 1, 4]


def test_a_fresh_rehearsal_that_was_stopped_goes_on_unless_something_changed(frozen, monkeypatch):
    shutil.rmtree(frozen / "data" / "rehearsal")
    with monkeypatch.context() as patched:
        crash_at(patched, "predictions-water.json", True)
        with pytest.raises(Killed):
            step.main(["--rehearse-fresh"])
    masked = frozen / "data" / "rehearsal" / "fresh" / "derived" / "photos" / "masked" / "pr0" / "pr0-0.jpg"
    made = masked.stat().st_mtime_ns
    with monkeypatch.context() as patched:
        patched.setattr(final_report, "page", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            step.main(["--rehearse-fresh"])
    assert masked.stat().st_mtime_ns == made
    write("src/unseen_river/other.py")(frozen, monkeypatch)
    step.main(["--rehearse-fresh"])
    assert masked.stat().st_mtime_ns != made


# The freeze

def test_the_freeze_names_everything_the_run_uses(frozen):
    names = [line.split("  ")[1] for line in (frozen / "rules" / "FREEZE.txt").read_text().splitlines()]
    assert names == sorted([
        f"{RUN}/epoch-1.safetensors", f"{RUN}/run.json",
        *(f"data/fitted/{name}.npz" for name in ("season", "season_near", "brightness", "small_layer")),
        shortcuts.snow_text_file().relative_to(frozen).as_posix(),
        *(f"rules/{name}" for name in ("abstain.json", "LOCK.txt", "FREEZE.json")),
        *(f"results/practice/{name}.json" for name in ("simple", "decision", "shortcuts", "snow_check")),
        *(f"src/unseen_river/{name}.py" for name in ("score", "verdict", "other")), "scripts/07_final_test.py"])
    state = json.loads((frozen / "rules" / "FREEZE.json").read_bytes())
    assert state["versions"]["driver"] == "1.0" and "torch" in state["versions"]["packages"]
    assert state["models"] == {"water.safetensors": lock.checksum(store.DATA / "models" / "water.safetensors")}
    assert sorted(state["cameras"]) == GROUPS["final"]
    assert len(state["cameras"]["fi0"]["photos"]) == PHOTOS and state["cameras"]["fi6"]["photos"] == {}


def test_the_final_test_uses_no_other_script():
    text = (SCRIPTS / "07_final_test.py").read_text(encoding="utf-8")
    assert "importlib" not in text and "spec_from_file" not in text


def test_a_freeze_is_never_written_over(frozen):
    before = files(frozen)
    with pytest.raises(SystemExit, match="exists"):
        freeze_step.main([])
    assert files(frozen) == before


@pytest.mark.parametrize("change", [remove("data/rehearsal/fresh/PASSED.json"), write("src/unseen_river/other.py"),
                                    write("data/fitted/season.npz")])
def test_only_what_was_rehearsed_can_be_frozen(frozen, monkeypatch, change):
    remove("rules/FREEZE.txt")(frozen, monkeypatch)
    change(frozen, monkeypatch)
    with pytest.raises(SystemExit, match="--rehearse-fresh"):
        freeze_step.main([])
    assert not (frozen / "rules" / "FREEZE.txt").exists()


def test_line_endings_do_not_change_a_freeze_but_a_weight_does(frozen):
    text = frozen / "src" / "unseen_river" / "other.py"
    text.write_bytes(text.read_bytes().replace(b"\n", b"\r\n"))
    freeze.check_files(frozen)
    weights = frozen / RUN / "epoch-1.safetensors"
    weights.write_bytes(b"a\r\nb")
    changed = lock.checksum(weights)
    weights.write_bytes(b"a\nb")
    assert lock.checksum(weights) != changed


def test_methods_are_not_fitted_again_after_the_freeze(frozen):
    before = files(frozen)
    with pytest.raises(SystemExit, match="FREEZE.txt"):
        fit_step.main([])
    assert files(frozen) == before


# Fitted methods in files

@pytest.mark.parametrize("make", [
    baselines.Season, baselines.SeasonNear, baselines.Brightness,
    lambda: small_layer.SmallLayer(backbone="siglip2", size=224, penalty=3)])
def test_a_method_loaded_from_its_file_predicts_the_very_same(frozen, tmp_path, make):
    method, loaded = make(), make()
    method.fit(store.records("train"))
    method.save_fit(tmp_path / "fit.npz")
    loaded.load_fit(tmp_path / "fit.npz")
    for cam in store.records("practice"):
        np.testing.assert_array_equal(loaded.predict(cam), method.predict(cam))


def test_a_file_of_another_method_or_setting_is_refused(frozen, tmp_path):
    method = small_layer.SmallLayer(backbone="siglip2", size=224, penalty=3)
    method.fit(store.records("train"))
    method.save_fit(tmp_path / "fit.npz")
    for other in (small_layer.SmallLayer(backbone="siglip2", size=224, penalty=10), baselines.Season()):
        with pytest.raises(ValueError, match="another"):
            other.load_fit(tmp_path / "fit.npz")


def test_a_quick_rehearsal_is_not_enough_to_freeze(frozen):
    remove("rules/FREEZE.txt")(frozen, None)
    shutil.rmtree(frozen / "data" / "rehearsal")
    step.main(["--rehearse"])
    with pytest.raises(SystemExit, match="--rehearse-fresh"):
        freeze_step.main([])


@pytest.mark.parametrize("content, problem", [(b"no photo", "broken"), (None, "missing")])
def test_a_final_photo_that_is_no_use_must_be_recorded_before_the_freeze(frozen, content, problem):
    remove("rules/FREEZE.txt")(frozen, None)
    path = store.photo_path("fi2", "fi2-4.jpg", masked=False)
    path.write_bytes(content) if content else path.unlink()
    with pytest.raises(SystemExit, match=f"fi2/fi2-4.jpg.*{problem}"):
        freeze_step.main([])
    assert not (frozen / "rules" / "FREEZE.txt").exists()


def edit(name, change):
    """Changes a JSON file in the data folder: change(content) changes it in place."""
    def done(root, monkeypatch=None):
        path = store.DATA / name
        content = json.loads(path.read_bytes())
        change(content)
        store.write_json(path, content)
    return done


def site_of(sites, cam_id):
    return next(site for site in sites if site["site"] == f"s-{cam_id}")


@pytest.mark.parametrize("change, message", [
    (lambda sites: site_of(sites, "fi3").pop("lat"), "lat"),
    (lambda sites: site_of(sites, "fi3").update(tidal=None), "tidal"),
    (lambda sites: sites.remove(site_of(sites, "fi3")), "fi3"),
])
def test_every_final_site_needs_its_fields_to_be_frozen(frozen, change, message):
    remove("rules/FREEZE.txt")(frozen, None)
    edit("sites.json", change)(frozen)
    with pytest.raises(SystemExit, match=message):
        freeze_step.main([])


@pytest.mark.parametrize("field, value", [
    ("time", "yesterday-77"), ("time", None), ("time", "2026-03-01T18:00:00+02:00"), ("name", ""), ("name", 77),
    ("level", None), ("level", "77"), ("level", float("nan")), ("level", True), ("time", ...), ("name", ...),
    ("level", ...)])
def test_every_final_sample_must_be_usable_to_be_frozen_and_no_value_is_shown(frozen, field, value):
    remove("rules/FREEZE.txt")(frozen, None)
    before = (frozen / "rules" / "FREEZE.json").read_bytes()

    def spoil_two(saved):
        for sample in saved["samples"][3:5]:
            if value is ...:
                del sample[field]
            else:
                sample[field] = value

    edit("samples/fi3.json", spoil_two)(frozen)
    with pytest.raises(SystemExit) as stopped:
        freeze_step.main([])
    assert "2 of fi3's 16 samples have no usable time, name or level" in str(stopped.value)
    assert "77" not in str(stopped.value) and "2026" not in str(stopped.value)
    assert not (frozen / "rules" / "FREEZE.txt").exists() and (frozen / "rules" / "FREEZE.json").read_bytes() == before


# The final cameras' data, the computer and the models are the frozen ones

def spoil(name, content=b"x"):
    return lambda root, monkeypatch: (root / name).write_bytes(content)


def other_driver(root, monkeypatch):
    monkeypatch.setattr(environment, "driver", lambda: "2.0")


DATA_CHANGES = {
    "level": (edit("samples/fi3.json", lambda saved: saved["samples"][0].update(level=9.0)), "fi3's samples"),
    "lat": (edit("sites.json", lambda sites: site_of(sites, "fi3").update(lat=1.0)), "fi3's entry in data/sites.json"),
    "tidal": (edit("sites.json", lambda sites: site_of(sites, "fi3").update(tidal=False)), "fi3's entry"),
    "site gone": (edit("sites.json", lambda sites: sites.remove(site_of(sites, "fi3"))), "fi3"),
    "newly bad": (edit("bad_photos.json", lambda bad: bad.update(fi3={"fi3-0.jpg": "blank"})), "fi3's bad photos"),
    "no longer bad": (edit("bad_photos.json", lambda bad: bad["fi6"].popitem()), "fi6's bad photos"),
    "photo": (spoil("data/photos/original/fi3/fi3-1.jpg"), "fi3/fi3-1.jpg"),
    "photo gone": (remove("data/photos/original/fi3/fi3-1.jpg"), "fi3/fi3-1.jpg"),
    "driver": (other_driver, "driver"),
    "model": (spoil("data/models/water.safetensors"), "water.safetensors"),
    "sites garbled": (spoil("data/sites.json"), "sites.json"),
    "bad photos garbled": (spoil("data/bad_photos.json"), "bad_photos.json"),
    "samples garbled": (spoil("data/samples/fi3.json"), "fi3"),
    "run garbled": (spoil(f"{RUN}/run.json"), "run.json"),
    "run without its epoch": (spoil(f"{RUN}/run.json", b"{}"), "epoch"),
}


@pytest.mark.parametrize("change, message", DATA_CHANGES.values(), ids=DATA_CHANGES)
def test_changed_data_or_models_stop_a_start(frozen, monkeypatch, change, message):
    change(frozen, monkeypatch)
    refused(frozen, [], message)


@pytest.mark.parametrize("which", ["level", "tidal", "newly bad", "no longer bad", "photo", "driver", "model"])
def test_changed_data_or_models_stop_a_resume(frozen, monkeypatch, which):
    crashed(frozen, monkeypatch)
    change, message = DATA_CHANGES[which]
    change(frozen, monkeypatch)
    refused(frozen, ["--resume"], message)


def test_other_cameras_entries_in_the_shared_files_may_change(frozen):
    edit("sites.json", lambda sites: sites.append(dict(site="new")))(frozen)
    edit("bad_photos.json", lambda bad: bad.update(tr0={"x.jpg": "blank"}))(frozen)
    step.main([])


@pytest.mark.parametrize("name", [
    "photos/masked/fi1/fi1-0.jpg", "cache/water_amount/made-up--water/1/cover-1/fi1/fi1-0.jpg.json",
    "cache/features/m/r/features-1/cover-1/224/float16/fi1.npz", "rehearsal/quick/derived/photos/masked/fi1/a.jpg"])
def test_anything_made_from_a_final_photo_before_the_start_stops_it(frozen, name):
    (store.DATA / name).parent.mkdir(parents=True, exist_ok=True)
    (store.DATA / name).write_bytes(b"x")
    refused(frozen, [], f"data/{name.split('/fi1')[0]}/fi1")


def version_file():
    return store.DATA / "photos" / "masked" / captions.VERSION_FILE


@pytest.mark.parametrize("found, message", [("1\n", "copies of cover version '1'"), (None, "no version file")])
def test_copies_of_another_or_an_unknown_cover_version_are_not_ready(frozen, monkeypatch, found, message):
    version_file().unlink() if found is None else version_file().write_text(found)
    monkeypatch.setattr(store, "open_photo", lambda *a, **k: pytest.fail("a photo was opened"))
    with pytest.raises(ready.NotReady, match=message):
        ready.check_ready(resuming=False)


def test_copies_of_this_cover_version_are_ready(frozen):
    assert version_file().read_text() == f"{captions.COVER_VERSION}\n"
    assert ready.check_ready(resuming=False).new


@pytest.mark.parametrize("folder", [True, False], ids=["empty", "missing"])
def test_no_covered_copies_are_ready_and_the_check_writes_nothing(frozen, folder):
    masked = version_file().parent
    shutil.rmtree(masked)
    if folder:
        masked.mkdir()
    assert ready.check_ready(resuming=False).new
    assert masked.exists() == folder and not version_file().exists()


def test_a_wrong_cover_version_stops_the_final_test_before_it_is_marked_as_started(frozen):
    version_file().write_text("1\n")
    refused(frozen, [], "copies of cover version '1'")
    assert not (frozen / "results" / "final" / "STARTED.txt").exists()


@pytest.mark.parametrize("option, name", [("--rehearse", "quick"), ("--rehearse-fresh", "fresh")])
@pytest.mark.parametrize("found, message", [("1\n", "copies of cover version '1'"), (None, "no version file")])
def test_a_wrong_cover_version_stops_a_rehearsal_and_keeps_the_last_one(frozen, option, name, found, message):
    old = frozen / "data" / "rehearsal" / name / "RESULT.md"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("an old rehearsal\n")
    version_file().unlink() if found is None else version_file().write_text(found)
    before = files(frozen)
    with pytest.raises(SystemExit, match=f"REHEARSAL not started: .*{message}"):
        step.main([option])
    assert files(frozen) == before


def test_a_wrong_cover_version_stops_a_resume(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    version_file().write_text("1\n")
    refused(frozen, ["--resume"], "copies of cover version '1'")


# The models are tried before anything is started

def fails(*_, **__):
    raise OSError("it does not work")


@pytest.mark.parametrize("target, name", [
    (captions, "find_text"), (Segmenter, "__call__"), (small_layer, "_embed"), (shortcuts, "_embed_text"),
    (FineTuned, "predict")], ids=lambda value: getattr(value, "__name__", value))
def test_a_model_that_does_not_work_stops_the_start(frozen, monkeypatch, target, name):
    monkeypatch.setattr(target, name, fails)  # though all it would say is in the caches for practice photos
    refused(frozen, [], "it does not work")


def test_nothing_can_be_fetched_from_the_internet():
    code = ("import runpy, sys; runpy.run_path(sys.argv[1]); import huggingface_hub.constants as c; "
            "print(c.HF_HUB_OFFLINE)")
    found = subprocess.run([sys.executable, "-c", code, str(SCRIPTS / "07_final_test.py")],
                           capture_output=True, text=True, check=True, env=os.environ | {"HF_HUB_OFFLINE": "0"})
    assert found.stdout.strip() == "True"


# Photos that go bad

def test_a_photo_that_cannot_be_read_during_the_run_is_left_out_and_listed(frozen, monkeypatch):
    real = captions.cover_photo

    def cover(cam_id, name):
        if name == "fi2-5.jpg":  # the disk fails after the last check
            store.photo_path(cam_id, name, masked=False).write_bytes(b"broken")
        real(cam_id, name)

    monkeypatch.setattr(captions, "cover_photo", cover)
    for crash in ("bad_photos.json", "cover.json", "predictions-water.json"):
        with monkeypatch.context() as patched:
            crash_at(patched, crash, True)
            with pytest.raises(Killed):
                step.main(["--resume"] if crash != "bad_photos.json" else [])
        store._final_unlocked = False
    step.main(["--resume"])
    found = result(frozen)["bad_photos"]
    assert found["during"] == {"fi2": {"fi2-5.jpg": "broken"}}
    assert len(found["before"]["fi6"]) == PHOTOS
    assert "16 photos were left out as bad before the run, and 1 became unreadable during it" in page(frozen)
    assert {cam["cam_id"]: cam["photos"] for cam in result(frozen)["cameras"]}["fi2"] == PHOTOS - 1


def test_an_addition_the_run_did_not_record_is_refused(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    store.write_json(frozen / "results/final/steps/unreadable.json",
                     dict(rehearsal=False, result={"fi2": {"fi2-5.jpg": "broken"}}))
    edit("bad_photos.json", lambda bad: bad.update(fi2={"fi2-5.jpg": "broken", "fi2-6.jpg": "broken"}))(frozen)
    refused(frozen, ["--resume"], "fi2's bad photos")


def test_a_covered_copy_that_is_gone_is_made_again_by_resume(frozen, monkeypatch, unbroken):
    crashed(frozen, monkeypatch, "shortcuts.json")
    store.photo_path("fi2", "fi2-5.jpg", masked=True).unlink()
    step.main(["--resume"])
    assert store.photo_path("fi2", "fi2-5.jpg", masked=True).exists() and outcome(frozen) == unbroken[0]


def test_a_photo_changed_but_readable_stops_the_covering(frozen, monkeypatch):
    path = store.photo_path("fi2", "fi2-5.jpg", masked=False)
    good, real = path.read_bytes(), captions.cover_photo
    names = store.download_list("final")["fi1"]
    with monkeypatch.context() as patched:
        def cover(cam_id, name):
            if name == names[0]:  # covered long before it
                path.write_bytes(store.photo_path("fi2", "fi2-6.jpg", masked=False).read_bytes())
            real(cam_id, name)
        patched.setattr(captions, "cover_photo", cover)
        with pytest.raises(RuntimeError, match="fi2-5.jpg"):
            step.main([])
    assert not store.photo_path("fi2", "fi2-5.jpg", masked=True).exists()
    store._final_unlocked = False
    refused(frozen, ["--resume"], "fi2-5.jpg")
    path.write_bytes(good)
    step.main(["--resume"])


def test_an_original_damaged_after_covering_can_be_restored(frozen, monkeypatch, unbroken, capsys):
    path = store.photo_path("fi2", "fi2-5.jpg", masked=False)
    good, real = path.read_bytes(), final.predict
    with monkeypatch.context() as patched:
        def predict(method, cams):
            if len(cams) > 1:  # not in the trial before the start
                path.write_bytes(b"damaged")
            return real(method, cams)
        patched.setattr(final, "predict", predict)
        with pytest.raises(OSError):
            step.main([])
    assert "It checks the photos" in capsys.readouterr().out
    store._final_unlocked = False
    refused(frozen, ["--resume"], "04_photos.py download")
    path.write_bytes(good)
    step.main(["--resume"])
    assert outcome(frozen) == unbroken[0]


# A bug in the code stops the run

def head(root):
    return git(root, "rev-parse", "HEAD").strip()


def fix(root, note=True, also=None):
    """What rules/RULES.md asks for, up to the commit."""
    stopped = head(root)
    write("src/unseen_river/other.py", "# fixed\n")(root, None)
    if note:
        store.write_json(root / "rules" / "fixes.json", {stopped: "A made-up bug."} if note is True else note)
    if also:
        also(root, None)
    step.main(["--rehearse-fresh"])
    freeze_step.main(["--after-fix"])
    git(root, "add", "src", "rules")
    git(root, "commit", "-q", "-m", "fix")
    return stopped


def test_a_fixed_run_goes_on_and_the_result_says_so(frozen, monkeypatch, unbroken):
    crashed(frozen, monkeypatch)
    steps = frozen / "results" / "final" / "steps"
    kept = {path.name: path.stat().st_mtime_ns for path in steps.iterdir()}
    first = fix(frozen)
    with monkeypatch.context() as patched:
        crash_at(patched, "own_camera.json", True)
        with pytest.raises(Killed):
            step.main(["--resume"])
    store._final_unlocked = False
    second = head(frozen)
    started = (frozen / "results" / "final" / "STARTED.txt").read_text()
    step.main(["--resume"])
    assert (frozen / "results" / "final" / "STARTED.txt").read_text() == started
    found, text = result(frozen), page(frozen)
    assert kept.items() <= {path.name: path.stat().st_mtime_ns for path in steps.iterdir()}.items()
    assert [version["commit"] for version in found["versions"]] == [first, second]
    finished = ["cover", "cameras", "predictions-season", "predictions-season_near", "predictions-brightness"]
    assert found["fixes"] == [dict(stopped=first, fixed=second, reason="A made-up bug.",
                                   files=["src/unseen_river/other.py"], finished=finished)]
    for part in (first, second, "A made-up bug.", "bug in the code", "src/unseen_river/other.py",
                 f"git diff {first} {second}", ", ".join(finished), "The rules allow no change of a setting"):
        assert part in text, part
    assert "No setting" not in text  # which the program can't know
    before = json.loads(unbroken[0]["result.json"])
    assert found["summary"] == before["summary"] and before["fixes"] == []
    assert "bug" not in unbroken[0]["RESULT.md"].decode()


@pytest.mark.parametrize("note, message", [
    (False, "rules/fixes.json"), ({"0" * 40: "Another."}, "rules/fixes.json"), ("empty", "rules/fixes.json")])
def test_a_fix_needs_a_note_on_the_version_that_stopped(frozen, monkeypatch, note, message):
    crashed(frozen, monkeypatch)
    note = {head(frozen): " "} if note == "empty" else note
    with pytest.raises(SystemExit, match=message):
        fix(frozen, note)
    git(frozen, "commit", "-aqm", "fix without a note")
    before = files(frozen)
    with pytest.raises(SystemExit, match="Nothing was unlocked or written"):
        step.main(["--resume"])
    assert files(frozen) == before


def test_a_second_fix_is_listed_after_the_first(frozen, monkeypatch):
    crashed(frozen, monkeypatch, "cover.json")
    first = fix(frozen)
    with monkeypatch.context() as patched:
        crash_at(patched, "predictions-season.json", True)
        with pytest.raises(Killed):
            step.main(["--resume"])
    store._final_unlocked = False
    second = head(frozen)
    write("src/unseen_river/score2.py", "# more\n")(frozen, None)
    store.write_json(frozen / "rules" / "fixes.json", {first: "One.", second: "Two."})
    step.main(["--rehearse-fresh"])
    freeze_step.main(["--after-fix"])
    git(frozen, "add", "src", "rules")
    git(frozen, "commit", "-q", "-m", "second fix")
    step.main(["--resume"])
    fixes = result(frozen)["fixes"]
    assert [(one["stopped"], one["fixed"], one["reason"]) for one in fixes] == [
        (first, second, "One."), (second, head(frozen), "Two.")]
    assert [one["files"] for one in fixes] == [["src/unseen_river/other.py"], ["src/unseen_river/score2.py"]]
    assert [one["finished"] for one in fixes] == [[], ["cover", "cameras"]]
    assert "no step" in page(frozen)


def fix_by_hand(root, stopped):
    """A committed fix with its reason, a rehearsal and a FREEZE.txt that freeze.py did not write."""
    write("src/unseen_river/other.py", "# fixed\n")(root, None)
    store.write_json(root / "rules" / "fixes.json", {stopped: "A made-up bug."})
    step.main(["--rehearse-fresh"])
    freeze_by_hand(root)


def freeze_by_hand(root):
    write("rules/FREEZE.txt", lock.listing(root, freeze.names(root)))(root, None)
    git(root, "add", "src", "rules")
    git(root, "commit", "-q", "-m", "fix")


@pytest.mark.parametrize("left", ["result.json", "result.json.part", "RESULT.md.part"])
def test_no_new_code_once_there_is_a_result(frozen, monkeypatch, unbroken, left):
    crashed(frozen, monkeypatch, "RESULT.md")
    folder, stopped = frozen / "results" / "final", head(frozen)
    if left != "result.json":
        (folder / "result.json").replace(folder / left)
    with pytest.raises(SystemExit, match="there is a result"):
        fix(frozen)
    freeze_by_hand(frozen)
    refused(frozen, ["--resume"], "there is a result")
    git(frozen, "reset", "-q", "--hard", stopped)
    step.main(["--resume"])  # the code that was started with may still write the page
    assert {**outcome(frozen), f"{left}": b""} == {**unbroken[0], f"{left}": b""}


@pytest.mark.parametrize("how", ["deleted", "deleted and committed", "commit taken back"])
def test_no_new_code_after_a_result_was_committed(frozen, how):
    stopped = head(frozen)
    step.main([])
    store._final_unlocked = False
    git(frozen, "add", "-A")
    git(frozen, "commit", "-q", "-m", "result")
    if how == "commit taken back":
        git(frozen, "reset", "-q", "--soft", stopped)
        git(frozen, "reset", "-q")
    for name in ("RESULT.md", "result.json"):
        (frozen / "results" / "final" / name).unlink()
    if how == "deleted and committed":
        git(frozen, "add", "-A")
        git(frozen, "commit", "-q", "-m", "no result")
    fix_by_hand(frozen, stopped)
    refused(frozen, ["--resume"], "there is a result")
    with pytest.raises(SystemExit, match="there is a result"):
        freeze_step.main(["--after-fix"])


@pytest.mark.parametrize("rehearsed", ["never", "before the fix"])
def test_new_code_must_have_passed_a_fresh_rehearsal(frozen, monkeypatch, rehearsed):
    crashed(frozen, monkeypatch)
    if rehearsed == "never":
        shutil.rmtree(frozen / "data" / "rehearsal")
    stopped = head(frozen)
    write("src/unseen_river/other.py", "# fixed\n")(frozen, None)
    store.write_json(frozen / "rules" / "fixes.json", {stopped: "A made-up bug."})
    freeze_by_hand(frozen)
    refused(frozen, ["--resume"], "--rehearse-fresh")
    step.main(["--rehearse-fresh"])
    step.main(["--resume"])


def test_a_note_has_to_be_committed(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    fix(frozen)
    git(frozen, "rm", "-q", "--cached", "rules/fixes.json")
    git(frozen, "commit", "-q", "-m", "without the note")
    refused(frozen, ["--resume"], "rules/fixes.json")


def test_after_a_fix_only_code_may_differ(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    snow = write("results/practice/snow_check.json", '{"right": 95, "shown": 100, "threshold": 0.0}')
    with pytest.raises(SystemExit, match="snow_check.json"):
        fix(frozen, also=snow)
    # Even with a freeze written by hand:
    lines = lock.listing(frozen, freeze.names(frozen))
    write("rules/FREEZE.txt", lines)(frozen, None)
    git(frozen, "add", "src", "rules", "results/practice")
    git(frozen, "commit", "-q", "-m", "fix")
    refused(frozen, ["--resume"], "snow_check.json")


def test_after_a_fix_the_data_must_be_as_it_was_frozen(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    with pytest.raises(SystemExit, match="fi3's samples"):
        fix(frozen, also=DATA_CHANGES["level"][0])


def test_a_freeze_after_a_fix_needs_a_run_that_was_stopped(frozen):
    before = files(frozen)
    with pytest.raises(SystemExit, match="STARTED.txt is missing"):
        freeze_step.main(["--after-fix"])
    assert files(frozen) == before
    step.main([])
    with pytest.raises(SystemExit, match="finished"):
        freeze_step.main(["--after-fix"])


# Small things

def test_a_half_written_start_does_not_block_a_start(frozen, unbroken):
    write("results/final/STARTED.txt.part", "sta")(frozen, None)
    step.main([])
    assert outcome(frozen) == unbroken[0]


@pytest.mark.parametrize("name", ["results/practice/decision.json", "results/practice/simple.json",
                                  "results/practice/snow_check.json", "rules/abstain.json"])
@pytest.mark.parametrize("content", ["{", "{}", "[]"])
def test_a_garbled_file_is_named_and_nothing_is_rehearsed_or_frozen(frozen, name, content):
    (frozen / name).write_text(content)
    before = files(frozen)
    with pytest.raises(SystemExit, match=f"(?s){Path(name).name}") as stopped:
        step.main(["--rehearse"])
    assert "not started" in str(stopped.value) and files(frozen) == before


def test_the_advice_to_resume_is_given_only_when_it_can_work(frozen, monkeypatch, capsys):
    with monkeypatch.context() as patched:
        crash_at(patched, "predictions-water.json", True)
        real, loaded, hashed = FineTuned.__init__, [], []
        patched.setattr(FineTuned, "__init__", lambda self, run: loaded.append(1) or real(self, run))
        same = freeze.changes
        patched.setattr(freeze, "changes", lambda *a: hashed.append(1) or same(*a))
        with pytest.raises(Killed):
            step.main([])
        assert (len(loaded), len(hashed)) == (1, 1)  # before the start, and not again for the advice
    assert "go on with --resume" in capsys.readouterr().out
    store._final_unlocked = False
    with monkeypatch.context() as patched:
        def broken(*_):
            write("README.md")(frozen, None)
            raise ZeroDivisionError
        patched.setattr(final_report, "page", broken)
        with pytest.raises(ZeroDivisionError):
            step.main(["--resume"])
    printed = capsys.readouterr().out
    assert "--resume can't go on yet" in printed and "README.md" in printed
    remove("README.md")(frozen, None)
    store._final_unlocked = False
    step.main(["--resume"])
    store._final_unlocked = False
    with pytest.raises(SystemExit) as stopped:
        step.main([])
    assert "--resume" not in str(stopped.value) and "finished" in str(stopped.value)
