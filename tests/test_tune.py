"""The practice tuning and decision, on a made-up project. No card, weights or network.

Training is stood in for by a step that writes scripted scores, except in the one
test that runs the real step on a tiny stand-in for the vision model.
"""

import csv
import dataclasses
import functools
import importlib.util
import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from test_finetune import TinyBackbone
from unseen_river import baselines, finetune, lock, report, small_layer, store
from unseen_river.finetune import Config

SPEC = importlib.util.spec_from_file_location("tune", Path(__file__).parents[1] / "scripts" / "06_tune.py")
tune = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tune)

TRAIN = ["t0", "t1", "t2", "t3"]
PRACTICE = [f"pr{n}" for n in range(6)]
SIMPLE = dict(season=0.2, season_near=0.2, brightness=0.1, water=0.1, small_layer=0.4)


def config(backbone="siglip2", size=224, lr=1e-5, blocks=4, epochs=6, color=True, seed=1):
    return Config(backbone, size, lr, blocks, epochs, augment=True, seed=seed, color=color)


def key(c):
    return (c.backbone, c.size, c.lr, c.trainable_blocks, c.epochs, c.color)


FIRST_FOUR = [config("siglip2", 224), config("siglip2", 448), config("dinov2", 224), config("dinov2", 448)]


def write_simple(root, all_pairs=None, close=None, cameras=PRACTICE, methods=None):
    """results/practice/simple.json as 05_practice.py writes it, with each method's score on every camera."""
    close = SIMPLE | (close or {})
    all_pairs = close | (all_pairs or {})
    rows = [dict(cam_id=cam, huc4=f"02{n:02}", method=method, all_pairs=all_pairs[method], close_date=close[method])
            for n, cam in enumerate(cameras) for method in (methods or SIMPLE)]
    store.write_json(root / "results" / "practice" / "simple.json", dict(cameras=rows))


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Four training cameras, six practice cameras in six basins and one final one, all locked."""
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "SPLIT", tmp_path / "rules" / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    monkeypatch.setattr(tune.simple_step, "ROOT", tmp_path)
    monkeypatch.setattr(tune, "RESULTS", tmp_path / "results" / "practice")
    # Fewer resampling draws than the real 10,000: these made-up scores hardly differ, and it is slow.
    monkeypatch.setattr(report, "basin_range", functools.partial(report.basin_range, draws=1000))
    split = dict(train=TRAIN, practice=PRACTICE, final=["fi"], dropped=[], cameras={})
    sites = []
    rng = np.random.default_rng(0)
    for number, cam_id in enumerate(TRAIN + PRACTICE):
        huc4 = f"02{PRACTICE.index(cam_id):02}" if cam_id in PRACTICE else f"01{number:02}"
        split["cameras"][cam_id] = dict(site=f"s-{cam_id}", huc4=huc4, state="NY")
        sites.append(dict(site=f"s-{cam_id}", lat=40.0, lon=-90.0, tidal=False))
        samples = []
        for n in range(16):
            level = n / 16
            time = (datetime(2026, 3, 1, 18) + timedelta(days=3 * n)).isoformat()
            samples.append(dict(time=time, name=f"{cam_id}-{n}.jpg", level=level))
            pixels = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
            pixels[..., 0] = level * 250
            path = store.photo_path(cam_id, f"{cam_id}-{n}.jpg", masked=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(path, "JPEG", quality=95)
        store.write_json(store.DATA / "samples" / f"{cam_id}.json", dict(samples=samples, extremes=[]))
    store.write_json(store.DATA / "sites.json", sites)
    store.write_json(store.SPLIT, split)
    for name in lock.LOCKED:
        if not (tmp_path / name).exists():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(f"{name}\n")
    lock.write(tmp_path)
    write_simple(tmp_path)
    return tmp_path


class Killed(BaseException):
    pass


class FakeTraining:
    """Stands in for the child process: saves scripted scores and remembers what it was asked for.

    scores(config, camera number) gives (all pairs, close-date pairs); NaN for no score.
    """

    def __init__(self, scores=lambda config, n: (0.6, 0.6), die_at=None):
        self.scores, self.die_at, self.launched = scores, die_at, []

    def __call__(self, config, out):
        if len(self.launched) + 1 == self.die_at:
            raise Killed
        self.launched.append(config)
        train, practice = tune.load()
        rows = []
        for n, cam in enumerate(practice):
            all_pairs, close = self.scores(config, n)
            rows.append(dict(cam_id=cam.cam_id, huc4=cam.huc4, method=tune.FINETUNED,
                             all_pairs=all_pairs, close_date=close))
        tune.save_scores(out, config, train, practice, pd.DataFrame(rows), minutes=12.5)


def scripted(medians, otherwise=0.3):
    """Scores that give each listed setup its median, on both kinds of pairs."""
    table = {key(c): value for c, value in medians}
    return lambda c, n: (table.get(key(c), otherwise),) * 2


def rows_of(root):
    with open(root / "results" / "practice" / "configs.csv", newline="") as file:
        return list(csv.DictReader(file))


def decision(root):
    return (root / "results" / "practice" / "decision.md").read_text(encoding="utf-8")


# Which configurations are run

WINNER_FIRST = config("dinov2", 224)
WINNER_SECOND = config("dinov2", 224, blocks=12, lr=3e-6)
WINNER = dataclasses.replace(WINNER_SECOND, color=False)
SCRIPT = [(WINNER_FIRST, 0.5), (WINNER_SECOND, 0.6), (WINNER, 0.7)]

EXPECTED = FIRST_FOUR + [
    config("dinov2", 224, lr=3e-6), config("dinov2", 224, lr=3e-5),
    config("dinov2", 224, blocks=12, lr=3e-6), config("dinov2", 224, blocks=12, lr=1e-5),
    config("dinov2", 504, blocks=12, lr=3e-6), config("dinov2", 224, blocks=12, lr=3e-6, color=False),
    config("dinov2", 224, blocks=12, lr=3e-6, epochs=3), config("dinov2", 224, blocks=12, lr=3e-6, epochs=12),
]


def test_twelve_configurations_follow_the_scores_and_the_winner_gets_two_more_seeds(project):
    fake = FakeTraining(scripted(SCRIPT))
    tune.tune(fake)
    assert fake.launched == EXPECTED + [dataclasses.replace(WINNER, seed=2), dataclasses.replace(WINNER, seed=3)]
    rows = rows_of(project)
    assert [row["number"] for row in rows] == [str(n) for n in range(1, 13)] + ["10", "10"]
    assert [row["seed"] for row in rows] == ["1"] * 12 + ["2", "3"]
    assert "configuration 10" in decision(project)


def test_siglip2_is_tried_larger_at_512():
    assert tune.third_round(config("siglip2", 448))[0].size == 512
    assert tune.third_round(config("dinov2", 448))[0].size == 504


def test_every_configuration_has_all_augmentation_but_the_one_without_color_changes():
    every = tune.first_round() + tune.second_round(FIRST_FOUR[0]) + tune.third_round(FIRST_FOUR[0])
    assert len(every) == 12 and all(c.augment and c.seed == 1 for c in every)
    assert [n for n, c in enumerate(every, 1) if not c.color] == [10]


def test_ties_go_to_the_lower_number(project):
    fake = FakeTraining()  # everything scores the same
    tune.tune(fake)
    assert fake.launched[4] == config("siglip2", 224, lr=3e-6)  # rounds build on configuration 1
    assert fake.launched[8] == config("siglip2", 512)
    assert fake.launched[12:] == [config(seed=2), config(seed=3)]
    assert "configuration 1:" in decision(project)


def test_a_later_tie_also_goes_to_the_lower_number(project):
    six, ten = config("siglip2", 224, lr=3e-5), config("siglip2", 224, lr=3e-5, color=False)
    fake = FakeTraining(scripted([(six, 0.7), (ten, 0.7)]))
    tune.tune(fake)
    assert fake.launched[-1] == dataclasses.replace(six, seed=3)


def test_a_configuration_without_a_score_is_never_the_best():
    assert tune.best([float("nan"), 0.1, 0.1]) == 1  # counted from 0


def test_a_repeated_setup_uses_its_slot_and_the_finished_run(project, monkeypatch):
    second = tune.second_round
    monkeypatch.setattr(tune, "second_round", lambda base: [base, *second(base)[1:]])
    fake = FakeTraining()
    tune.tune(fake)
    assert len([c for c in fake.launched if c.seed == 1]) == 11
    rows = rows_of(project)
    assert len(rows) == 14
    assert rows[4]["note"] == "same setup as configuration 1: its run is reused"
    assert rows[4]["close_date_median"] == rows[0]["close_date_median"]
    assert "Configuration 5 repeats the setup of configuration 1" in decision(project)


# Stopping and going on

def test_after_a_crash_between_runs_only_the_rest_are_run(project):
    tune.tune(FakeTraining(scripted(SCRIPT)))
    whole = {name: (project / "results" / "practice" / name).read_bytes() for name in ("configs.csv", "decision.md")}
    for folder in (store.DATA / "runs").rglob("practice_scores.json"):
        folder.unlink()
    for name in whole:
        (project / "results" / "practice" / name).unlink()

    with pytest.raises(Killed):
        tune.tune(FakeTraining(scripted(SCRIPT), die_at=6))
    assert len(rows_of(project)) == 5  # written after each configuration
    assert not (project / "results" / "practice" / "decision.md").exists()

    again = FakeTraining(scripted(SCRIPT))
    tune.tune(again)
    assert again.launched[0] == EXPECTED[5] and len(again.launched) == 9
    assert {name: (project / "results" / "practice" / name).read_bytes() for name in whole} == whole

    nothing = FakeTraining(scripted(SCRIPT))
    tune.tune(nothing)
    assert nothing.launched == []


def test_saved_scores_are_not_used_once_a_practice_photo_changes(project):
    tune.tune(FakeTraining())
    store.write_json(store.DATA / "bad_photos.json", {"pr0": {"pr0-0.jpg": "blank"}})
    fake = FakeTraining()
    tune.tune(fake)
    assert len(fake.launched) == 14


def test_a_run_that_leaves_no_scores_stops_the_script(project):
    with pytest.raises(SystemExit, match="left no scores"):
        tune.tune(lambda config, out: None)


# The three seeds

def test_a_camera_without_a_score_in_any_seed_has_none_in_the_average():
    def table(all_pairs, close):
        return pd.DataFrame(dict(cam_id=["a", "b"], huc4=["1", "2"], method="finetuned",
                                 all_pairs=all_pairs, close_date=close))

    found = tune.average([table([0.1, 0.4], [0.3, 0.5]), table([0.2, 0.4], [np.nan, 0.6]),
                          table([0.6, 0.4], [0.9, 0.7])])
    assert found.cam_id.tolist() == ["a", "b"]
    assert found.all_pairs.tolist() == pytest.approx([0.3, 0.4])
    assert np.isnan(found.close_date[0]) and found.close_date[1] == pytest.approx(0.6)


def test_three_equal_scores_average_to_exactly_that_score():
    # Or a model tied with the small layer would seem to beat it, by a rounding error, and ship.
    tables = [pd.DataFrame(dict(cam_id=["a"], huc4=["1"], method="finetuned", all_pairs=[0.4], close_date=[0.4]))] * 3
    found = tune.average(tables)
    assert found.all_pairs[0] == 0.4 and found.close_date[0] == 0.4


@pytest.mark.parametrize("seeds, small", [
    ((1 / 45, 2 / 45, 36 / 45), 13 / 45),  # their mean is one rounding step from 13/45
    ((0.3, 0.3, 0.3), 0.1 + 0.2),  # and the small layer's score can be a step off too
])
def test_an_exact_tie_with_the_small_layer_is_no_gain(project, seeds, small):
    write_simple(project, close=dict(small_layer=small))
    tune.tune(FakeTraining(lambda c, n: (seeds[c.seed - 1],) * 2))
    text = decision(project)
    assert "**Small layer ships.**" in text
    assert "| fine-tuned over small_layer | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |" in text


def test_configurations_that_tie_but_for_rounding_go_to_the_lower_number(project):
    fake = FakeTraining(lambda c, n: (0.1 + 0.2 if c.lr == 3e-5 else 0.3,) * 2)  # 6 is a step above the rest
    tune.tune(fake)
    assert fake.launched[-1] == config(seed=3)


def test_the_decision_is_taken_on_the_three_seed_average(project):
    def scores(c, n):
        if c.seed == 2 and n == 0:
            return 0.9, float("nan")
        return {1: 0.9, 2: 0.6, 3: 0.3}[c.seed], {1: 0.9, 2: 0.6, 3: 0.3}[c.seed]

    tune.tune(FakeTraining(scores))
    [line] = [line for line in decision(project).splitlines() if line.startswith("| fine-tuned |")]
    assert line == ("| fine-tuned | +0.600 [+0.600, +0.650] | 80 | 6 "
                    "| +0.600 [+0.600, +0.600] | 80 | 5 |")


# The two verdicts

@pytest.mark.parametrize("fine, small, season, season_near, fine_all, ships, verdict", [
    (0.6, 0.4, 0.2, 0.2, 0.6, "fine-tuned", "GO"),
    (0.4, 0.4, 0.2, 0.2, 0.4, "small layer", "GO"),
    (0.1, 0.6, 0.2, 0.2, 0.1, "small layer", "GO"),  # judged on the small layer: fine-tuned would stop
    (0.6, 0.4, 0.6, 0.2, 0.6, "fine-tuned", "STOP"),
    (0.6, 0.4, 0.2, 0.6, 0.6, "fine-tuned", "STOP"),
    (0.1, 0.5, 0.5, 0.2, 0.1, "small layer", "STOP"),
    (0.6, 0.4, 0.55, 0.2, 0.6, "fine-tuned", "ASK"),
    (0.6, 0.4, 0.2, 0.2, 0.3, "fine-tuned", "ASK"),  # all pairs below 0.35
    (0.2, 0.4, 0.35, 0.2, 0.2, "small layer", "ASK"),
])
def test_both_verdicts(project, fine, small, season, season_near, fine_all, ships, verdict):
    write_simple(project, close=dict(small_layer=small, season=season, season_near=season_near))
    tune.tune(FakeTraining(lambda c, n: (fine_all, fine)))
    text = decision(project)
    assert f"**{ships.capitalize()} ships.**" in text.replace("Fine-tuned model", "Fine-tuned")
    assert f"**{verdict}.**" in text
    assert tune.NEXT[verdict] in text


# What is written

def test_exactly_these_files_are_written(project):
    fake = FakeTraining(lambda c, n: (0.5, 0.6 if n else float("nan")))
    tune.tune(fake)
    assert sorted(path.name for path in (project / "results" / "practice").iterdir()) == [
        "configs.csv", "decision.json", "decision.md", "simple.json"]

    text = (project / "results" / "practice" / "configs.csv").read_bytes().decode()
    assert "\r" not in text
    assert text.splitlines()[:2] == [
        "number,backbone,size,lr,trainable_blocks,epochs,augment,color,seed,"
        "all_pairs_median,all_pairs_low,all_pairs_high,all_pairs_cameras,"
        "close_date_median,close_date_low,close_date_high,close_date_cameras,minutes,note",
        "1,siglip2,224,1e-05,4,6,True,True,1,0.5,0.5,0.5,6,0.6,0.6,0.6,5,12.5,",
    ]

    winner = "data/runs/tune/siglip2-224-lr1e-05-blocks4-epochs6-seed1"
    assert decision(project) == f"""# Practice decision

6 practice cameras. Each score is the median over cameras with its 95% range from resampling river basins.
"Right of 100" is how many of 100 pairs the median stands for.

## All methods

| Method | All pairs | Right of 100 | Cameras | Close-date pairs | Right of 100 | Cameras |
|---|---|---|---|---|---|---|
| season | +0.200 [+0.200, +0.200] | 60 | 6 | +0.200 [+0.200, +0.200] | 60 | 6 |
| season_near | +0.200 [+0.200, +0.200] | 60 | 6 | +0.200 [+0.200, +0.200] | 60 | 6 |
| brightness | +0.100 [+0.100, +0.100] | 55 | 6 | +0.100 [+0.100, +0.100] | 55 | 6 |
| water | +0.100 [+0.100, +0.100] | 55 | 6 | +0.100 [+0.100, +0.100] | 55 | 6 |
| small_layer | +0.400 [+0.400, +0.400] | 70 | 6 | +0.400 [+0.400, +0.400] | 70 | 6 |
| fine-tuned | +0.500 [+0.500, +0.500] | 75 | 6 | +0.600 [+0.600, +0.600] | 80 | 5 |

"fine-tuned" is the winning setup, configuration 1: siglip2 at 224, learning rate 1e-05, 4 blocks trained,
6 epochs, all augmentation. Its score on each camera is the average over seeds 1, 2 and 3.
The run that would ship is seed 1, in `{winner}`.
All 12 configurations are in `configs.csv`.

## Gains

A gain is the median over cameras of the first method's score minus the second's.

| Gain | All pairs | Close-date pairs |
|---|---|---|
| small_layer over season | +0.200 [+0.200, +0.200] | +0.200 [+0.200, +0.200] |
| small_layer over season_near | +0.200 [+0.200, +0.200] | +0.200 [+0.200, +0.200] |
| small_layer over brightness | +0.300 [+0.300, +0.300] | +0.300 [+0.300, +0.300] |
| small_layer over water | +0.300 [+0.300, +0.300] | +0.300 [+0.300, +0.300] |
| fine-tuned over season | +0.300 [+0.300, +0.300] | +0.400 [+0.400, +0.400] |
| fine-tuned over season_near | +0.300 [+0.300, +0.300] | +0.400 [+0.400, +0.400] |
| fine-tuned over brightness | +0.400 [+0.400, +0.400] | +0.500 [+0.500, +0.500] |
| fine-tuned over water | +0.400 [+0.400, +0.400] | +0.500 [+0.500, +0.500] |
| fine-tuned over small_layer | +0.100 [+0.100, +0.100] | +0.200 [+0.200, +0.200] |

## Does the extra training earn its place?

**Fine-tuned model ships.** On close-date pairs its gain over the small layer is +0.200 [+0.200, +0.200].
The whole range is above 0.

What happens next: it is the model. The one that ships is the seed 1 run. The small layer goes through the
final test too, and both results are published.

## Go or stop

**GO.** Judged on the fine-tuned model, the model that would ship. Its all-pairs median is +0.500
(Go needs at least 0.35). Its close-date gain over season is +0.400 [+0.400, +0.400] and over season_near
+0.400 [+0.400, +0.400] (Go needs both medians at least 0.10 with the whole range above 0; a range that
includes 0 or lies below it means Stop).

What happens next: continue to the shortcut checks, "cannot tell" and the one-time final test.

## A limit

The fine-tuned setup was the best of 12 on these same cameras, so its practice score is a little flattering. The final test isn't.
"""


def test_an_old_decision_is_removed_before_a_new_one_is_worked_out(project):
    old = project / "results" / "practice" / "decision.md"
    old.write_text("an old decision\n")
    with pytest.raises(Killed):
        tune.tune(FakeTraining(die_at=1))
    assert not old.exists()


def test_a_refused_start_leaves_the_old_decision(project):
    old = project / "results" / "practice" / "decision.md"
    old.write_text("an old decision\n")
    (project / "rules" / "LOCK.txt").unlink()
    with pytest.raises(SystemExit):
        tune.tune(FakeTraining())
    assert old.read_text() == "an old decision\n"


# Before anything starts

def refused(project, message):
    fake = FakeTraining()
    with pytest.raises(SystemExit, match=message):
        tune.tune(fake)
    assert fake.launched == []
    assert not (project / "results" / "practice" / "configs.csv").exists()


def test_nothing_starts_without_the_lock(project):
    (project / "rules" / "LOCK.txt").unlink()
    refused(project, "LOCK.txt is missing")


def test_nothing_starts_when_a_locked_file_has_changed(project):
    (project / "rules" / "RULES.md").write_text("changed\n")
    refused(project, "RULES.md has changed")


def test_nothing_starts_without_the_simple_scores(project):
    (project / "results" / "practice" / "simple.json").unlink()
    refused(project, "05_practice.py")


@pytest.mark.parametrize("cameras, methods", [
    (PRACTICE[1:], None), (PRACTICE + ["other"], None), (PRACTICE, ["season", "small_layer"]),
    (PRACTICE + PRACTICE[:1], None),
], ids=["a camera missing", "a camera too many", "methods missing", "a camera twice"])
def test_nothing_starts_unless_the_simple_scores_cover_the_practice_cameras(project, cameras, methods):
    write_simple(project, cameras=cameras, methods=methods)
    refused(project, "does not cover exactly the current practice cameras")


def test_the_final_group_is_never_asked_for(project, monkeypatch):
    asked, records = [], store.records
    monkeypatch.setattr(store, "records", lambda group: asked.append(group) or records(group))
    tune.tune(FakeTraining())
    assert set(asked) == {"train", "practice"}


def test_the_plan_is_printed_at_the_start(project, capsys):
    with pytest.raises(Killed):
        tune.tune(FakeTraining(die_at=1))
    printed = capsys.readouterr().out
    assert "4 training cameras, 6 practice cameras" in printed
    assert " 4  dinov2 448" in printed and "12  best of 1 to 8" in printed
    assert "seeds 2 and 3" in printed and "12 GB" in printed


def test_plan_lists_what_is_known_without_training(project, monkeypatch, capsys):
    monkeypatch.setattr(tune, "tune", lambda *args: pytest.fail("started tuning"))
    tune.main(["--plan"])
    printed = capsys.readouterr().out
    assert " 1  siglip2 224  lr 1e-05  4 blocks  6 epochs  all augmentation" in printed
    assert " 5  best of 1 to 4 (not known yet)" in printed
    assert "12  best of 1 to 8 (not known yet)" in printed
    assert not (store.DATA / "runs").exists()


def test_plan_follows_the_scores_saved_so_far(project, capsys):
    with pytest.raises(Killed):
        tune.tune(FakeTraining(scripted(SCRIPT), die_at=7))
    capsys.readouterr()
    tune.main(["--plan"])
    printed = capsys.readouterr().out
    assert " 6  dinov2 224  lr 3e-05" in printed and "close-date median +0.300" in printed
    assert " 9  best of 1 to 8 (not known yet)" in printed
    assert "not checked against the current photos or settings" in printed


# The process each training run gets

def test_each_run_is_its_own_process(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(tune.subprocess, "run", lambda command: seen.append(command) or SimpleNamespace(returncode=0))
    tune.in_child(config(), tmp_path / "run")
    [command] = seen
    assert command[0] == tune.sys.executable and "-u" in command
    assert Path(command[command.index("-u") + 1]).name == "06_tune.py"
    assert Config(**json.loads(command[command.index("--run") + 1])) == config()
    assert command[command.index("--out") + 1] == str(tmp_path / "run")


def test_a_crashed_run_stops_the_script(monkeypatch, tmp_path):
    monkeypatch.setattr(tune.subprocess, "run", lambda command: SimpleNamespace(returncode=3))
    with pytest.raises(SystemExit, match="exit code 3.*error above"):
        tune.in_child(config(), tmp_path / "run")


def test_a_child_waits_for_the_card_and_then_runs_its_one_configuration(project, monkeypatch, tmp_path):
    did = []
    monkeypatch.setattr(tune, "wait_for_card", lambda: did.append("waited"))
    monkeypatch.setattr(tune, "train_and_score",
                        lambda config, out, train, practice: did.append((config, out, len(train), len(practice))))
    tune.main(["--run", json.dumps(dataclasses.asdict(config(seed=2))), "--out", str(tmp_path / "x")])
    assert did == ["waited", (config(seed=2), tmp_path / "x", 4, 6)]


def test_waiting_for_the_card_says_so_now_and_then(capsys):
    free = iter([2000] * 25 + [13000])
    slept = []
    tune.wait_for_card(lambda: next(free), slept.append)
    assert slept == [60] * 25
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and "2.0 GB free" in lines[0]


def test_a_free_card_is_not_waited_for(capsys):
    tune.wait_for_card(lambda: 12582, lambda seconds: pytest.fail("waited"))  # this PC with nothing running
    assert capsys.readouterr().out == ""


def test_the_wait_is_for_twelve_gigabytes_and_no_more():
    free, slept = iter([12287, 12288]), []
    tune.wait_for_card(lambda: next(free), slept.append)
    assert slept == [60]


def test_a_run_that_finds_the_card_taken_is_started_again_after_a_wait(monkeypatch, tmp_path, capsys):
    events = []
    codes = iter([tune.CARD_BUSY, tune.CARD_BUSY, 0])
    monkeypatch.setattr(tune.subprocess, "run",
                        lambda command: events.append("ran") or SimpleNamespace(returncode=next(codes)))
    tune.in_child(config(), tmp_path / "run", sleep=events.append)
    assert events == ["ran", 60, "ran", 60, "ran"]
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and all("under 12 GB free" in line for line in lines)


@pytest.mark.parametrize("free, raised, code", [
    (12 * 1024**3 - 1, SystemExit, 75),  # the card check of a real run
    (12 * 1024**3, RuntimeError, None),  # anything else is a failure like any other
])
def test_only_a_taken_card_has_its_own_exit_code(project, monkeypatch, tmp_path, free, raised, code):
    monkeypatch.setattr(tune, "wait_for_card", lambda: None)
    monkeypatch.setattr(tune.finetune.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tune.finetune.torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(tune.finetune.torch.cuda, "mem_get_info", lambda: (free, 16 * 1024**3))

    def train_and_score(config, out, train, practice):
        baselines.check_card()
        raise RuntimeError("something else")

    monkeypatch.setattr(tune, "train_and_score", train_and_score)
    with pytest.raises(raised) as error:
        tune.main(["--run", json.dumps(dataclasses.asdict(config())), "--out", str(tmp_path / "x")])
    assert code is None or error.value.code == tune.CARD_BUSY == code


# Waiting when nvidia-smi fails

@pytest.mark.parametrize("failure", [
    subprocess.CalledProcessError(9, "nvidia-smi", stderr="driver not loaded"), ValueError("[N/A]"), OSError("busy"),
])
def test_a_failed_reading_counts_as_not_free_yet(capsys, failure):
    readings, slept = iter([failure, 13000]), []

    def free():
        found = next(readings)
        if isinstance(found, Exception):
            raise found
        return found

    tune.wait_for_card(free, slept.append)
    assert slept == [60]
    assert "could not read the free card memory" in capsys.readouterr().out


def test_without_nvidia_smi_the_script_stops():
    def free():
        raise FileNotFoundError("nvidia-smi")

    with pytest.raises(SystemExit, match="nvidia-smi was not found"):
        tune.wait_for_card(free, lambda seconds: pytest.fail("waited"))


def test_free_memory_is_read_from_nvidia_smi(monkeypatch):
    def run(command, **options):
        assert command[0] == "nvidia-smi"
        return SimpleNamespace(stdout="12884\n")

    monkeypatch.setattr(tune.subprocess, "run", run)
    assert tune.free_card_memory() == 12884


def test_a_real_run_trains_scores_and_saves(project, monkeypatch):
    monkeypatch.setattr(small_layer, "pretrained",
                        lambda backbone, revision, dtype: (TinyBackbone().to(dtype), [0.5] * 3, [0.5] * 3))
    monkeypatch.setattr(finetune, "PAIRS_PER_CAMERA", 4)
    train, practice = tune.load()
    small = config(blocks=1, epochs=2)
    out = tune.run_folder(small)
    tune.train_and_score(small, out, train, practice, device="cpu")
    saved = tune.saved_scores(out, small, train, practice)
    assert saved["scores"].cam_id.tolist() == PRACTICE
    assert set(saved["scores"].method) == {"finetuned"}
    assert saved["scores"].close_date.notna().all() and saved["minutes"] > 0
    assert tune.saved_scores(out, config(blocks=1, epochs=3), train, practice) is None


@pytest.mark.parametrize("finetuned, ships", [(0.6, "finetuned"), (0.3, "small_layer")])
def test_which_model_ships_is_saved_for_later_steps(project, finetuned, ships):
    tune.tune(FakeTraining(scripted([], otherwise=finetuned)))
    saved = json.loads((project / "results" / "practice" / "decision.json").read_bytes())
    train, practice = tune.load()
    assert saved == dict(ships=ships, run="data/runs/tune/siglip2-224-lr1e-05-blocks4-epochs6-seed1",
                         gain_over_small=dict.fromkeys(("median", "low", "high"), pytest.approx(finetuned - 0.4)),
                         inputs=tune.decision_inputs(project / "results" / "practice" / "simple.json", train, practice))
    assert f"**{'Fine-tuned model' if ships == 'finetuned' else 'Small layer'} ships.**" in decision(project)


def test_an_old_choice_of_model_is_removed_with_the_old_decision(project):
    old = project / "results" / "practice" / "decision.json"
    old.write_text("{}")
    with pytest.raises(Killed):
        tune.tune(FakeTraining(die_at=1))
    assert not old.exists()
