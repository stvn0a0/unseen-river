"""The one-time final test, on a made-up project in a temporary folder with small stand-in models.

The project is built once with the real scripts for steps 5, 6c, 6d, the
rehearsal and the freeze, and copied for each test.
"""

import functools
import importlib.util
import json
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from unseen_river import (baselines, captions, final, final_report, finetune, freeze, lock, report, shortcuts,
                          small_layer, store)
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
    monkeypatch.setattr(shortcuts, "snowy", lambda cam, threshold=0.0, device="cuda": np.arange(len(cam.names)) < 2)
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
            pixels[:16, :16] = round(level * 60)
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
    abstain_step.main([])
    fit_step.main([])
    step.main(["--rehearse"])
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


def refused(root, arguments, message):
    """Running with these arguments stops with the message, having unlocked and written nothing."""
    before = files(root)
    with pytest.raises(SystemExit) as stopped:
        step.main(arguments)
    assert message in str(stopped.value) and "Nothing was unlocked or written" in str(stopped.value)
    assert store._final_unlocked is False and files(root) == before


# The guard

def test_only_the_final_test_script_opens_the_guard():
    repo = Path(__file__).parents[1]
    using = {path.relative_to(repo).as_posix(): path.read_text(encoding="utf-8").count("unlock_final")
             for folder in ("src", "scripts") for path in (repo / folder).rglob("*.py")}
    assert {name: count for name, count in using.items() if count} == {
        "src/unseen_river/store.py": 2, "scripts/07_final_test.py": 1}  # its definition and a mention; the call
    assert [path.name for folder in ("src", "scripts") for path in (repo / folder).rglob("*.py")
            if "_final_unlocked" in path.read_text(encoding="utf-8")] == ["store.py"]


def test_the_final_test_is_marked_as_started_before_the_guard_opens(frozen, monkeypatch):
    def unlock():
        started = (frozen / "results" / "final" / "STARTED.txt").read_text().splitlines()
        assert [line.split()[0] for line in started] == ["started", "commit", "freeze"]
        assert started[1].split()[1] == git(frozen, "rev-parse", "HEAD").strip()
        assert started[2].split()[1] == lock.checksum(frozen / "rules" / "FREEZE.txt")
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "unlock_final", unlock)
    with pytest.raises(KeyboardInterrupt):
        step.main([])
    assert not (frozen / "data" / "photos" / "masked" / "fi0").exists()


@pytest.mark.parametrize("arguments", [["--rehearse", "--resume"], ["--res"], ["--size", "448"], ["x"]])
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


def test_a_photo_recorded_as_bad_need_not_be_there(frozen):
    remove("data/photos/original/fi1/fi1-3.jpg")(frozen, None)
    store.write_json(store.DATA / "bad_photos.json", store.bad_photos() | {"fi1": {"fi1-3.jpg": "missing (404)"}})
    step.main([])
    assert {row["cam_id"]: row["photos"] for row in result(frozen)["cameras"]}["fi1"] == PHOTOS - 1


def test_it_runs_once(frozen):
    step.main([])
    store._final_unlocked = False
    refused(frozen, [], "STARTED.txt")
    refused(frozen, ["--resume"], "finished")
    git(frozen, "add", "-A")
    git(frozen, "commit", "-q", "-m", "result")
    refused(frozen, [], "STARTED.txt")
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
        return outcome(root), list(asked)


WRITTEN = [*(f"{name}.json" for name in final.STEPS), "result.json", "STARTED.txt"]


def test_every_step_is_saved(unbroken):
    assert sorted(unbroken[0]) == sorted(
        [*(f"steps/{name}.json" for name in final.STEPS), "result.json", "RESULT.md"])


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
    # Without its two snowy photos a camera is scored anew; with all of them, as saved.
    assert [what for what, _ in asked].count("finetuned") == 7
    assert before.items() <= {path.name: path.stat().st_mtime_ns for path in steps.iterdir()}.items()


def test_a_crash_in_the_report_loses_no_scores(frozen, monkeypatch, unbroken):
    with monkeypatch.context() as patched:
        patched.setattr(final_report, "page", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            step.main([])
    asked.clear()
    store._final_unlocked = False
    step.main(["--resume"])
    assert asked == [] and outcome(frozen) == unbroken[0]


NOT_RESUMABLE = {
    "another commit": (commit(write("README.md")), "commit"),
    "change not committed": (write("README.md"), "README.md"),
    "a file that is not the run's": (write("results/final/notes.txt"), "results/final/notes.txt"),
    "rules changed": (write("rules/RULES.md"), "rules/RULES.md has changed"),
    "code changed": (write("src/unseen_river/other.py"), "other.py has changed"),
    "started garbled": (write("results/final/STARTED.txt", "yes\n"), "STARTED.txt"),
    "other freeze": (lambda root, _: (root / "results/final/STARTED.txt").write_text(
        f"started 2026-01-01T00:00:00Z\ncommit {git(root, 'rev-parse', 'HEAD').strip()}\nfreeze abc\n"), "freeze"),
    "card busy": (busy_card, "less than 12 GB free"),
}


@pytest.mark.parametrize("change, message", NOT_RESUMABLE.values(), ids=NOT_RESUMABLE)
def test_resume_refuses_anything_but_the_same_run(frozen, monkeypatch, change, message):
    crashed(frozen, monkeypatch)
    change(frozen, monkeypatch)
    refused(frozen, ["--resume"], message)


def test_resume_needs_a_started_run(frozen):
    refused(frozen, ["--resume"], "STARTED.txt is missing")


def test_resume_stops_if_the_levels_have_changed_since(frozen, monkeypatch):
    crashed(frozen, monkeypatch)
    set_levels(lambda level, n: level + 1)
    with pytest.raises(RuntimeError, match="changed since"):
        step.main(["--resume"])


# The result

def set_levels(change):
    """Gives the final cameras that have a score other levels: change(level, photo number)."""
    for cam_id in GROUPS["final"][:SCORED]:
        path = store.DATA / "samples" / f"{cam_id}.json"
        saved = store.read_json(path, None)
        for n, photo in enumerate(saved["samples"]):
            photo["level"] = change(photo["level"], n)
        store.write_json(path, saved)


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
                 "The model puts"):
        assert part in text, part
    assert "fi0" not in text  # no camera is singled out
    assert "nan" not in text.lower()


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


# The rehearsal

def test_a_rehearsal_uses_practice_cameras_and_says_so_everywhere(frozen, capsys):
    shutil.rmtree(frozen / "data" / "rehearsal")
    before = files(frozen, but=["data"])
    for _ in range(2):
        step.main(["--rehearse"])
        assert store._final_unlocked is False and files(frozen, but=["data"]) == before
    printed = capsys.readouterr().out.splitlines()
    assert printed and all(line.startswith("REHEARSAL") for line in printed)
    folder = frozen / "data" / "rehearsal"
    assert page(frozen, "data/rehearsal").startswith("REHEARSAL on practice cameras")
    for path in folder.rglob("*.json"):
        assert json.loads(path.read_bytes())["rehearsal"] is True, path
    assert {row["cam_id"] for row in result(frozen, "data/rehearsal")["scores"]} == set(GROUPS["practice"])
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
    ("results/practice/simple.json", ("cameras", 0, "close_date"), "season"),
    ("results/practice/simple.json", ("summary", "all_pairs", "water", "high"), "water"),
    ("results/practice/simple.json", ("own_camera", "cameras", 0, "all_pairs"), "own_camera"),
    (f"{RUN}/practice_scores.json", ("scores", 3, "all_pairs"), "finetuned"),
    ("rules/abstain.json", ("accuracy",), "cannot tell"),
])
def test_a_rehearsal_fails_on_any_other_number(frozen, name, keys, said):
    nudge(frozen, name, *keys)
    with pytest.raises(SystemExit, match=f"(?s)REHEARSAL FAILED.*{said}"):
        step.main(["--rehearse"])
    assert not (frozen / "data" / "rehearsal" / "PASSED.txt").exists()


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


# The freeze

def test_the_freeze_names_everything_the_run_uses(frozen):
    names = [line.split("  ")[1] for line in (frozen / "rules" / "FREEZE.txt").read_text().splitlines()]
    assert names == sorted([
        f"{RUN}/epoch-1.safetensors", f"{RUN}/run.json",
        *(f"data/fitted/{name}.npz" for name in ("season", "season_near", "brightness", "small_layer")),
        "rules/abstain.json", "results/practice/simple.json", "results/practice/decision.json",
        *(f"src/unseen_river/{name}.py" for name in ("score", "verdict", "other")), "scripts/07_final_test.py"])


def test_the_final_test_uses_no_other_script():
    text = (SCRIPTS / "07_final_test.py").read_text(encoding="utf-8")
    assert "importlib" not in text and "spec_from_file" not in text


def test_a_freeze_is_never_written_over(frozen):
    before = files(frozen)
    with pytest.raises(SystemExit, match="exists"):
        freeze_step.main([])
    assert files(frozen) == before


@pytest.mark.parametrize("change", [remove("data/rehearsal/PASSED.txt"), write("src/unseen_river/other.py"),
                                    write("data/fitted/season.npz")])
def test_only_what_was_rehearsed_can_be_frozen(frozen, monkeypatch, change):
    remove("rules/FREEZE.txt")(frozen, monkeypatch)
    change(frozen, monkeypatch)
    with pytest.raises(SystemExit, match="--rehearse"):
        freeze_step.main([])
    assert not (frozen / "rules" / "FREEZE.txt").exists()


def test_line_endings_do_not_change_a_freeze_but_a_weight_does(frozen):
    text = frozen / "src" / "unseen_river" / "other.py"
    text.write_bytes(text.read_bytes().replace(b"\n", b"\r\n"))
    freeze.check(frozen)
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
