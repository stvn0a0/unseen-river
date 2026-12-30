# Unseen River

**Can one model read a river it has never seen?** It looks at two photos from the same river camera and says which
one shows higher water. I trained it on 324 US river cameras, then tested it once on 105 cameras in river basins it
had never seen. The government's own gauges were the judge.

**[Play against the model: river.stvn0a0.dev](https://river.stvn0a0.dev)** ·
**[Read the case study](https://stvn0a0.dev/work/unseen-river/)**

**The answer: it can, more often than not.** When both photos are from about the same time of year, it puts 74 of
100 pairs in the right order on the middle camera (95% range 72 to 76). Guessing gets 50, and going by the time of
year gets 56. On 15 of the 105 cameras it barely beats guessing.

**The hard part is not being fooled.** Many rivers are high in spring, so a model could score well just by noticing
green leaves. That's why the main score only compares photos from
[about the same time of year](#why-the-same-time-of-year-matters).

**What I built:** the code that collects the photos and gauge readings, the split that keeps whole river basins apart,
the training on pairs of photos, a one-time test with rules locked beforehand, and the game. **Off the shelf:** the
DINOv2 vision model I started from, the text detector that finds the dates on photos (RapidOCR), the model that
measures the amount of water (BEiT), and the photos and gauge readings themselves.

**To check it:** play the game, or [work out the 74 from the saved results](#check-the-numbers) with plain Python.

![Pairs in the right order, out of 100, on cameras the model never saw. Trained model 74, small trained layer 68, amount of water in the picture 59, time of year with nearby cameras 56, time of year 54, brightness and color 50.](docs/images/result.svg)

| Method | Same time of year | Any two photos |
|---|---|---|
| **Trained model** | **74** of 100 | **78** of 100 |
| Small trained layer | 68 | 71 |
| Amount of water in the picture | 59 | 63 |
| Time of year, nearby cameras weighing more | 56 | 63 |
| Time of year | 54 | 61 |
| Brightness and color | 50 | 49 |

Each number is for the middle camera (the median). Everything, with ranges, is in
[RESULT.md](results/final/RESULT.md).

## Why "the same time of year" matters

Many rivers are high in spring and low in fall. A model that only noticed green leaves could look clever without ever
looking at the water. So the main score uses pairs whose days of the year are at most 30 apart, where the calendar
barely helps.

## How it was tested

- **The rules came first.** The cameras, the scoring and what counts as a pass were
  [written down](rules/RULES.md) and locked before any training (tag `rules-locked`).
- **Whole river basins were kept apart.** Neighboring rivers share storms, so no basin is in two groups: 324 cameras
  for training, 70 for practice and 105 for the final test. One river is still in two groups, because it crosses many
  basins: the Missouri, with training cameras in North Dakota and test cameras hundreds of miles downstream.
- **The final test ran once.** The model, photos and code were frozen first (tag `frozen-before-test`). The run
  hit a two-hour time limit on my computer and went on from its last saved step, with nothing changed.
- **Shortcuts were checked.** The date and time printed on the photos are painted over. Leaving them in changes the
  score by 0.002. Leaving out the snowy photos raises it slightly.

## Tested again every day

Once a day, the frozen model scores one new midday photo from each of the 105 test cameras. Each is compared with the
same camera's photos from the 30 days before, and the gauge has the answer. Every day is saved on the branch
[`record`](https://github.com/stvn0a0/unseen-river/tree/record) and never changed. The running numbers are on
[the page](https://river.stvn0a0.dev/#live). They are averages over the cameras, and counted that way the final test
gave 72, and 55 for the time of year.

## Where it fails

- **Some rivers fool it.** On 15 of the 105 cameras it is barely better than guessing: fewer than 60 of 100 pairs
  right.
- **Cameras that moved are harder.** On the 11 whose view shifted during the period, it gets about 65 of 100,
  against 75 on the 83 that didn't move. With only 11 cameras that is uncertain (95% range 61 to 78).
- **It gives an order, not a level.** It can't say how many feet the water rose, and it isn't a flood warning.
- **It is slightly too sure of itself on new cameras.** It can say "cannot tell". It then answers 76 of 100 pairs and
  gets 77 of 100 of those right. The cutoff was set on the practice cameras to get 80 right there.
- **Daytime only.** All photos are from about 10 AM to 3 PM, from June 2025 to December 2026.
- **The painting isn't perfect.** About 1 of 100 photos checked by eye still had a faint date, mostly from the same
  few cameras.

## How it works

The model is [DINOv2](https://huggingface.co/facebook/dinov2-base), a vision model that already knows how to look at
pictures. I trained its last 4 of 12 blocks on pairs of photos: it gives each photo a number, and the photo with
higher water should get the higher one. The numbers mean nothing by themselves. Only their order within one camera
counts.

The small trained layer keeps the vision model as it is and trains only the last step. It was the score to beat. The
trained model beat it by 0.09 on the final cameras (95% range 0.05 to 0.10, on a scale where 0 is guessing and 1 is
perfect).

Five short lessons explain the ideas from the start:

1. [The score and the split](docs/lessons/01-rank-score-and-split.md)
2. [Learning from pairs](docs/lessons/02-pairwise-loss.md)
3. [Saying "cannot tell"](docs/lessons/03-cannot-tell.md)
4. [Picking fair pairs for the game](docs/lessons/04-the-game.md)
5. [Testing it again every day](docs/lessons/05-the-live-record.md)

The [design](docs/design.md) has every decision, and [earlier work](docs/prior-work.md) says who did what before.

## Credit

Photos and gauge readings are from the US Geological Survey. The core idea, one network tested on cameras it never
saw, was published by Vandaele and others in 2023 and tested on 4 cameras. RiverSight reads levels in feet on many of
these US cameras by fitting each one to its own history. What is new here, as far as I could find, is the size of
the test on unseen cameras ([my search](docs/prior-work.md)).

## Check the numbers

This needs only a copy of the repo and Python 3. It takes the model's saved score on each camera and works out the 74:

```sh
python -c "import json, statistics as s; r = json.load(open('results/final/result.json')); print(50 + 50 * s.median(x['close_date'] for x in r['scores'] if x['method'] == 'finetuned'))"
```

It prints `74.41585329784087`. `python scripts/08_chart.py` draws the chart above again from the same file, and
`git status` should then show no change.

This checks only the last step. The scores themselves can't be worked out again from the repo alone, because the
photos and the gauge readings aren't in it. The trained model is
[a release](https://github.com/stvn0a0/unseen-river/releases/tag/model-v1).

## Install

Python 3.14 (I used 3.14.11 on Windows). Install the CUDA build of PyTorch first, then the package:

```sh
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install torch -c constraints.txt --index-url https://download.pytorch.org/whl/cu130
.venv/Scripts/python -m pip install -e ".[dev]" -c constraints.txt
```

[constraints.txt](constraints.txt) pins every package to the version the model was trained and tested with. This
should print `2.14.1+cu130 13.0`, the PyTorch version and its CUDA version:

```sh
.venv/Scripts/python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

I have only installed it on Windows. PyTorch is a 2 GB download, and the finished `.venv` takes about 4 GB.

To refresh the pins, install into a new `.venv` without `-c constraints.txt`, run the tests, and put what
`.venv/Scripts/python -m pip freeze --exclude-editable` prints in place of the list. With other versions, scores can
differ slightly from the ones in `results/`.

The steps are the numbered files in `scripts/`, in order. Each says at the top what it does and what it needs. The
photos (about 11 GB, and 18 GB more for the covered copies) and the gauge readings are not in this repo. Of the trained
models, only the final one is public, as [a release](https://github.com/stvn0a0/unseen-river/releases/tag/model-v1).

Repeating the training needs an NVIDIA graphics card with 12 GB free. I used an RTX 4080 SUPER, where all the
fine-tuning was estimated at 24 hours at most ([timing](results/practice/timing.md)). Collecting the gauge readings
was estimated at one to three nights ([design](docs/design.md)).

## Test

```sh
.venv/Scripts/python -m pytest
```

Allow 15 minutes. The tests need no graphics card, photos or model downloads. On December 27, 2026 all passed: 924, and
5 more were skipped because they only check the live page. The page's tests need Microsoft Edge and Node, and are
skipped without them. `.venv/Scripts/python -m pytest tests/test_score.py tests/test_split.py` is a quick start: it
checks only the scoring and the split.

## License

The code is under the [MIT license](LICENSE). The river photos and gauge readings are from the US Geological Survey, and
the page's typeface, Overpass, is under the [Open Font License](site/fonts/OFL.txt).
