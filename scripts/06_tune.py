"""Step 6: try 12 fine-tuning setups, give the best one three runs, and apply the rules.

Each setup is judged by its median close-date score on the practice cameras. Each
training run is its own process, so the graphics card's memory is freed between
runs, and each waits for 12 GB of the card to be free. Runs are kept in
data/runs/tune and none is deleted. Stopping this script loses at most the epoch
being trained: run it again and it goes on.

Writes results/practice/configs.csv after each configuration, and
results/practice/decision.md, with decision.json for later steps, at the end. It takes many hours; see
results/practice/timing.md. Run it after scripts/05_practice.py:

    .venv/Scripts/python.exe -u scripts/06_tune.py >> data/tune.log 2>&1

--plan lists the configurations known so far, and trains nothing.
"""

import argparse
import csv
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from unseen_river import finetune, report, store
from unseen_river.baselines import NEEDED_MEMORY, CardBusy
from unseen_river.finetune import Config
from unseen_river.score import pairs_right
from unseen_river.verdict import practice_verdict, ship_finetuned

# Step 5 has the checks to pass before any fitting, so they are taken from there.
_SPEC = importlib.util.spec_from_file_location("simple_step", Path(__file__).with_name("05_practice.py"))
simple_step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(simple_step)

RESULTS = Path(__file__).resolve().parents[1] / "results" / "practice"
SIMPLE_METHODS = ("season", "season_near", "brightness", "water", "small_layer")
FINETUNED = "finetuned"  # the model's name in tables of scores
SCORES_FILE = "practice_scores.json"  # in a run's folder
COLUMNS = list(simple_step.COLUMNS)  # all_pairs, close_date

BASE_LR, BASE_BLOCKS, BASE_EPOCHS = 1e-5, 4, 6
ALL_BLOCKS = 12  # both vision models have this many
LARGEST_SIZE = {"siglip2": 512, "dinov2": 504}
# What a configuration is, before the best of the earlier ones is known.
LATER_ROUNDS = {
    4: ("best of 1 to 4", ["learning rate 3e-6", "learning rate 3e-5",
                           "all blocks trained, learning rate 3e-6", "all blocks trained, learning rate 1e-5"]),
    8: ("best of 1 to 8", ["size 512 (504 for DINOv2)", "no color changes", "half the epochs",
                           "double the epochs"]),
}

# The card has to show this much free before a run starts. The run's own check can
# still find a little less, because CUDA takes some as soon as the card is touched.
NEEDED_MIB = NEEDED_MEMORY // 1024**2
CARD_BUSY = 75  # the exit code of a run whose own check found the card taken
WAIT_SECONDS = 60
SAY_EVERY = 10  # waits between two lines saying so

# What each verdict means, in the words of rules/RULES.md.
NEXT = {
    "GO": 'continue to the shortcut checks, "cannot tell" and the one-time final test.',
    "STOP": "stop and decide before any more work.",
    "ASK": "stop and decide before any more work, with a recommendation.",
}
LIMIT = ("The fine-tuned setup was the best of 12 on these same cameras, so its practice score is a little "
         "flattering. The final test isn't.")


# Which configurations

def first_round() -> list[Config]:
    return [Config(backbone, size, BASE_LR, BASE_BLOCKS, BASE_EPOCHS, augment=True, seed=1)
            for backbone in ("siglip2", "dinov2") for size in (224, 448)]


def second_round(base: Config) -> list[Config]:
    return [dataclasses.replace(base, lr=3e-6), dataclasses.replace(base, lr=3e-5),
            dataclasses.replace(base, trainable_blocks=ALL_BLOCKS, lr=3e-6),
            dataclasses.replace(base, trainable_blocks=ALL_BLOCKS, lr=1e-5)]


def third_round(base: Config) -> list[Config]:
    return [dataclasses.replace(base, size=LARGEST_SIZE[base.backbone]), dataclasses.replace(base, color=False),
            dataclasses.replace(base, epochs=BASE_EPOCHS // 2), dataclasses.replace(base, epochs=BASE_EPOCHS * 2)]


def best(medians: list[float]) -> int:
    """Where the highest median is; ties go to the first. NaN, no score, is below every score."""
    return max(range(len(medians)), key=lambda n: -math.inf if math.isnan(medians[n]) else medians[n])


def augmentation(config: Config) -> str:
    return "all augmentation" if config.color else "no color changes"


def described(config: Config) -> str:
    return (f"{config.backbone} at {config.size}, learning rate {config.lr:g}, {config.trainable_blocks} blocks "
            f"trained, {config.epochs} epochs, {augmentation(config)}")


def plan_line(number: int, config: Config) -> str:
    return (f"{number:2}  {config.backbone} {config.size}  lr {config.lr:g}  {config.trainable_blocks} blocks  "
            f"{config.epochs} epochs  {augmentation(config)}")


def print_unknown(count: int, note: str = "") -> None:
    """The lines of the round that follows the first count configurations, before its base is known."""
    base, variations = LATER_ROUNDS[count]
    for number, variation in enumerate(variations, count + 1):
        print(f"{number:2}  {base}{note}: {variation}")


# Runs and their scores

# Scores are kept to this many decimals before anything compares them, so that a
# rounding error can't turn an exact tie into a gain or a better configuration.
DECIMALS = 12

def run_folder(config: Config) -> Path:
    """The same setup and seed always give the same folder, so a repeated setup is run once."""
    color = "" if config.color else "-nocolor"
    name = (f"{config.backbone}-{config.size}-lr{config.lr:g}-blocks{config.trainable_blocks}"
            f"-epochs{config.epochs}{color}-seed{config.seed}")
    return store.DATA / "runs" / "tune" / name


def save_scores(out: Path, config: Config, train: list, practice: list, scores: pd.DataFrame,
                minutes: float) -> None:
    store.write_json(out / SCORES_FILE, dict(
        run=finetune.run_settings(config, train), practice=finetune.fingerprint(practice),
        scores=simple_step.without_nan(scores.to_dict("records")), minutes=minutes))


def _table(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=report.COLUMNS).astype(dict.fromkeys(COLUMNS, float))
    return table.round(dict.fromkeys(COLUMNS, DECIMALS))


def close_median(scores: pd.DataFrame) -> float:
    """What a configuration is ranked by."""
    return round(report.summary(scores, "close_date")[FINETUNED]["median"], DECIMALS)


def saved_scores(out: Path, config: Config, train: list, practice: list) -> dict | None:
    """The run's scores and minutes, or None unless they are of these settings and cameras."""
    saved = store.read_json(out / SCORES_FILE, None)
    if (saved is None or saved["run"] != finetune.run_settings(config, train)
            or saved["practice"] != finetune.fingerprint(practice)):
        return None
    return dict(scores=_table(saved["scores"]), minutes=saved["minutes"])


def train_and_score(config: Config, out: Path, train: list, practice: list, device: str = "cuda") -> None:
    """Finish the run in out, score the practice cameras with it and save the scores."""
    finetune.train(config, train, out, device)
    started = time.perf_counter()
    scores = report.evaluate({FINETUNED: finetune.FineTuned(out, device)}, practice)
    history = store.read_json(out / finetune.RUN_FILE, None)["history"]
    seconds = time.perf_counter() - started + sum(epoch["seconds"] for epoch in history)
    save_scores(out, config, train, practice, scores, seconds / 60)


# The process of one run

def free_card_memory() -> int:
    """Free memory of the first graphics card in MiB, asked without taking any of it."""
    found = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True)
    return int(found.stdout.splitlines()[0])


def wait_for_card(free=free_card_memory, sleep=time.sleep) -> None:
    waits = 0
    while True:
        try:
            found = free()
        except FileNotFoundError:
            sys.exit("nvidia-smi was not found, so the free memory of the graphics card can't be read.")
        except (subprocess.CalledProcessError, OSError, ValueError, IndexError) as error:
            reason = (getattr(error, "stderr", None) or str(error)).strip()
            print(f"could not read the free card memory, so waiting: {reason}", flush=True)
        else:
            if found >= NEEDED_MIB:
                return
            if waits % SAY_EVERY == 0:
                print(f"waiting for the graphics card: {found / 1024:.1f} GB free, "
                      f"{NEEDED_MIB / 1024:.1f} GB needed", flush=True)
        sleep(WAIT_SECONDS)
        waits += 1


def in_child(config: Config, out: Path, sleep=time.sleep) -> None:
    """Train and score in a process of its own. Stops this script if that one fails.

    A run that found the card taken is not a failure: it is started again after a wait.
    """
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--run", json.dumps(dataclasses.asdict(config)), "--out", str(out)]
    while (code := subprocess.run(command).returncode) == CARD_BUSY:
        print(f"the run found under 12 GB free on the card: trying again in {WAIT_SECONDS} s", flush=True)
        sleep(WAIT_SECONDS)
    if code:
        sys.exit(f"the run in {out} failed with exit code {code}: see the error above. "
                 "Run this script again to go on from where it stopped.")


# Before anything

def load() -> tuple[list, list]:
    """The training and practice cameras, or a message about what is not ready."""
    return simple_step.load()


def simple_scores(practice: list) -> pd.DataFrame:
    """The simple methods' scores from step 5, which must be of these practice cameras."""
    path = RESULTS / "simple.json"
    if not path.exists():
        sys.exit(f"{path} is missing: run scripts/05_practice.py first.")
    scores = _table(store.read_json(path, None)["cameras"])
    expected = sorted((cam.cam_id, method) for cam in practice for method in SIMPLE_METHODS)
    if sorted(zip(scores.cam_id, scores.method)) != expected:
        sys.exit(f"{path} does not cover exactly the current practice cameras: run scripts/05_practice.py again.")
    return scores


# Tables

def average(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Each camera's scores averaged over runs, listed in the same order in every table.

    A camera without a score in any run has none.
    """
    for table in tables[1:]:
        assert table.cam_id.tolist() == tables[0].cam_id.tolist()
    mean = tables[0].copy()
    for column in COLUMNS:
        mean[column] = np.mean([table[column].to_numpy(float) for table in tables], axis=0).round(DECIMALS)
    return mean


def _number(value: float):
    return "" if math.isnan(value) else round(value, 4)


def config_row(number: int, config: Config, scores: pd.DataFrame, minutes: float, note: str) -> dict:
    row = dict(number=number, **dataclasses.asdict(config))
    for column in COLUMNS:
        [found] = report.summary(scores, column).values()
        row |= {f"{column}_{key}": _number(found[key]) for key in ("median", "low", "high")}
        row[f"{column}_cameras"] = found["cameras"]
    return row | dict(minutes=round(minutes, 1), note=note)


def write_configs(rows: list[dict]) -> None:
    text = io.StringIO()
    # As Config lists them, but with the seed last.
    settings = sorted((field.name for field in dataclasses.fields(Config)), key="seed".__eq__)
    scores = [f"{column}_{key}" for column in COLUMNS for key in ("median", "low", "high", "cameras")]
    writer = csv.DictWriter(text, ["number", *settings, *scores, "minutes", "note"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    store.write_atomically(RESULTS / "configs.csv", lambda file: file.write(text.getvalue().encode()))


def _with_range(gain: dict) -> str:
    return f"{gain['median']:+.3f} [{gain['low']:+.3f}, {gain['high']:+.3f}]"


def _method_cells(found: dict) -> str:
    if not found["cameras"]:
        return "no score | | 0"
    return f"{_with_range(found)} | {100 * pairs_right(found['median']):.0f} | {found['cameras']}"


def shipping_model(scores: pd.DataFrame) -> str:
    """FINETUNED or "small_layer", whichever rules/RULES.md says ships."""
    return FINETUNED if ship_finetuned(report.gain(scores, FINETUNED, "small_layer", "close_date")) else "small_layer"


def decision_inputs(simple: Path, train: list, practice: list) -> dict:
    """What a decision was made from, so that a later step can tell if it is out of date."""
    text = json.dumps(store.read_json(simple, None), sort_keys=True)
    return dict(simple=hashlib.sha256(text.encode()).hexdigest(), train=finetune.fingerprint(train),
                practice=finetune.fingerprint(practice))


def decision_text(scores: pd.DataFrame, number: int, winner: Config, repeats: list[str]) -> str:
    """decision.md from every method's per-camera scores, the model's averaged over its seeds."""
    names = {method: method for method in SIMPLE_METHODS} | {FINETUNED: "fine-tuned"}
    summary = {column: report.summary(scores, column) for column in COLUMNS}
    methods = "\n".join(
        f"| {name} | {_method_cells(summary['all_pairs'][method])} | {_method_cells(summary['close_date'][method])} |"
        for method, name in names.items())
    pairs = [(method, other) for method in ("small_layer", FINETUNED) for other in SIMPLE_METHODS[:-1]]
    pairs.append((FINETUNED, "small_layer"))
    gains = "\n".join(
        f"| {names[method]} over {other} | " + " | ".join(
            _with_range(report.gain(scores, method, other, column)._asdict()) for column in COLUMNS) + " |"
        for method, other in pairs)

    over_small = report.gain(scores, FINETUNED, "small_layer", "close_date")
    shipping = shipping_model(scores)
    if shipping == FINETUNED:
        ships = f"""**Fine-tuned model ships.** On close-date pairs its gain over the small layer is {
            _with_range(over_small._asdict())}.
The whole range is above 0.

What happens next: it is the model. The one that ships is the seed 1 run. The small layer goes through the
final test too, and both results are published."""
    else:
        ships = f"""**Small layer ships.** On close-date pairs the fine-tuned model's gain over it is {
            _with_range(over_small._asdict())}.
Its range does not lie wholly above 0.

What happens next: the small layer is the model, and the page says the extra training didn't help. Both go
through the final test, and both results are published."""

    median = summary["all_pairs"][shipping]["median"]
    seasons = [report.gain(scores, shipping, season, "close_date") for season in ("season", "season_near")]
    verdict = practice_verdict(median, seasons)
    model = "fine-tuned model" if shipping == FINETUNED else "small layer"
    repeated = "".join(f"\n{line}" for line in repeats)

    return f"""# Practice decision

{scores.cam_id.nunique()} practice cameras. Each score is the median over cameras with its 95% range from resampling river basins.
"Right of 100" is how many of 100 pairs the median stands for.

## All methods

| Method | All pairs | Right of 100 | Cameras | Close-date pairs | Right of 100 | Cameras |
|---|---|---|---|---|---|---|
{methods}

"fine-tuned" is the winning setup, configuration {number}: {winner.backbone} at {winner.size}, learning rate {winner.lr:g}, {winner.trainable_blocks} blocks trained,
{winner.epochs} epochs, {augmentation(winner)}. Its score on each camera is the average over seeds 1, 2 and 3.
The run that would ship is seed 1, in `{run_folder(winner).relative_to(store.DATA.parent).as_posix()}`.
All 12 configurations are in `configs.csv`.{repeated}

## Gains

A gain is the median over cameras of the first method's score minus the second's.

| Gain | All pairs | Close-date pairs |
|---|---|---|
{gains}

## Does the extra training earn its place?

{ships}

## Go or stop

**{verdict}.** Judged on the {model}, the model that would ship. Its all-pairs median is {median:+.3f}
(Go needs at least 0.35). Its close-date gain over season is {_with_range(seasons[0]._asdict())} and over season_near
{_with_range(seasons[1]._asdict())} (Go needs both medians at least 0.10 with the whole range above 0; a range that
includes 0 or lies below it means Stop).

What happens next: {NEXT[verdict]}

## A limit

{LIMIT}
"""


# The whole step

def print_start(train: list, practice: list) -> None:
    print(f"{len(train)} training cameras, {len(practice)} practice cameras\n")
    for number, config in enumerate(first_round(), 1):
        print(plan_line(number, config))
    for count in LATER_ROUNDS:
        print_unknown(count)
    print(f"""
Then the best of all 12 gets two more runs, with seeds 2 and 3, and the rules are applied.
Each run is its own process and waits until 12 GB of the graphics card is free.
Runs are kept in {run_folder(first_round()[0]).parent}, about 370 MB each.
Stopping is safe: run this script again and it goes on.""", flush=True)


def tune(launch=in_child) -> None:
    """Run what is left of the 12 configurations and the two extra seeds, then write the decision.

    launch(config, out) finishes one run and saves its scores.
    """
    train, practice = load()
    simple = simple_scores(practice)
    inputs = decision_inputs(RESULTS / "simple.json", train, practice)  # as they are now, before the runs
    # A decision from an earlier start must not pass for this one's while the runs go on.
    for name in ("decision.md", "decision.json"):
        (RESULTS / name).unlink(missing_ok=True)
    print_start(train, practice)
    rows, repeats = [], []

    def run(number: int, config: Config, note: str = "") -> pd.DataFrame:
        out = run_folder(config)
        saved = saved_scores(out, config, train, practice)
        if saved is None:
            print(f"\nconfiguration {number}, seed {config.seed}: {described(config)}", flush=True)
            launch(config, out)
            saved = saved_scores(out, config, train, practice)
            if saved is None:
                sys.exit(f"the run in {out} left no scores for these cameras and settings.")
        rows.append(config_row(number, config, saved["scores"], saved["minutes"], note))
        write_configs(rows)
        print(f"configuration {number}, seed {config.seed}: close-date median "
              f"{rows[-1]['close_date_median']}", flush=True)
        return saved["scores"]

    configs, scores, medians = [], [], []
    for next_round in (lambda _: first_round(), second_round, third_round):
        base = configs[best(medians)] if configs else None
        for config in next_round(base):
            number, note = len(configs) + 1, ""
            if config in configs:
                first = configs.index(config) + 1
                note = f"same setup as configuration {first}: its run is reused"
                repeats.append(f"Configuration {number} repeats the setup of configuration {first}, "
                               "so it reuses that run.")
            configs.append(config)
            scores.append(run(number, config, note))
            medians.append(close_median(scores[-1]))

    chosen = best(medians)
    winner, number = configs[chosen], chosen + 1
    print(f"\nthe best is configuration {number}: {described(winner)}", flush=True)
    seeds = [scores[chosen]] + [run(number, dataclasses.replace(winner, seed=seed)) for seed in (2, 3)]

    everything = pd.concat([simple, average(seeds)], ignore_index=True)
    text = decision_text(everything, number, winner, repeats)
    store.write_atomically(RESULTS / "decision.md", lambda file: file.write(text.encode()))
    # The same choice for scripts to read: which model ships, and the fine-tuned run that would.
    store.write_json(RESULTS / "decision.json", dict(
        ships=shipping_model(everything), run=run_folder(winner).relative_to(store.DATA.parent).as_posix(),
        inputs=inputs))
    print(f"\n{text}\nWrote {RESULTS / 'decision.md'}", flush=True)


def show_plan() -> None:
    """Print the configurations known so far, from the scores already saved. Trains nothing."""
    configs, medians = [], []

    def show(config: Config) -> None:
        configs.append(config)
        saved = store.read_json(run_folder(config) / SCORES_FILE, None)
        line = plan_line(len(configs), config)
        if saved is None:
            medians.append(None)
            print(line)
        else:
            median = close_median(_table(saved["scores"]))
            medians.append(median)
            print(f"{line}  close-date median {median:+.3f}")

    for config in first_round():
        show(config)
    for count, next_round in ((4, second_round), (8, third_round)):
        if len(configs) == count and None not in medians:
            for config in next_round(configs[best(medians)]):
                show(config)
        else:
            print_unknown(count, " (not known yet)")
    if any(median is not None for median in medians):
        print("The listed scores were not checked against the current photos or settings.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Try 12 fine-tuning setups and apply the rules.")
    parser.add_argument("--plan", action="store_true", help="list the configurations known so far; train nothing")
    parser.add_argument("--run", help=argparse.SUPPRESS)  # one run's config, for the process of its own
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.plan:
        show_plan()
    elif args.run:
        train, practice = load()
        wait_for_card()
        try:
            train_and_score(Config(**json.loads(args.run)), args.out, train, practice)
        except CardBusy:
            sys.exit(CARD_BUSY)  # in_child says so and starts the run again
    else:
        tune()


if __name__ == "__main__":
    main()
