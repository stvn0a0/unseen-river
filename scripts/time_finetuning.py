"""Time fine-tuning on the graphics card, and write results/practice/timing.md.

Each line of the table is a real run of finetune.train() for one epoch, then
scoring some photos with what it trained. It uses made-up photos of 1280x720
pixels in a temporary folder. With --real it uses photos of training cameras,
which needs scripts/04_photos.py to have finished. It needs 12 GB of the card free.
"""

import argparse
import math
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from unseen_river import finetune, store

RESULTS = Path(__file__).resolve().parents[1] / "results" / "practice" / "timing.md"
LONG, SHORT = 200, 40  # steps
RUNS = [  # backbone, size, trainable blocks, steps
    ("siglip2", 224, 4, LONG), ("siglip2", 448, 4, LONG),
    ("dinov2", 224, 4, SHORT), ("dinov2", 448, 4, SHORT),
    ("siglip2", 224, 12, SHORT), ("siglip2", 448, 12, SHORT), ("siglip2", 512, 12, SHORT),
    ("dinov2", 448, 12, SHORT), ("dinov2", 504, 12, SHORT),
]
CAMERAS, PHOTOS = 32, 24  # made up
SCORED = 256  # photos

# What Task 11 will run, for the estimate.
TRAINING_CAMERAS, PRACTICE_PHOTOS = 324, 70 * 200
EPOCHS = 6  # of a plain configuration; one of the 12 has half as many and one twice as many


def made_up_cameras(folder: Path) -> list[store.CameraRecord]:
    """Cameras whose photos are smooth noise with some grain, saved as JPEGs of about 200 KB."""
    store.DATA, store.SPLIT = folder / "data", folder / "split.json"
    rng = np.random.default_rng(0)
    # 400 cameras are in the real split, and it is read again for every photo.
    store.write_json(store.SPLIT, dict(
        train=[f"cam{n}" for n in range(400)], practice=[], final=[], dropped=[],
        cameras={f"cam{n}": dict(site=f"USGS-{n:08}", huc4="0101", state="NY") for n in range(400)}))
    cams = []
    for number in range(CAMERAS):
        cam_id = f"cam{number}"
        names = [f"{cam_id}-{n}.jpg" for n in range(PHOTOS)]
        for name in names:
            smooth = Image.fromarray(rng.integers(0, 256, (45, 80, 3), dtype=np.uint8)).resize((1280, 720))
            grain = rng.normal(0, 6, (720, 1280, 1))
            path = store.photo_path(cam_id, name, masked=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.clip(np.asarray(smooth) + grain, 0, 255).astype(np.uint8)).save(path, quality=85)
        times = [datetime(2025, 6, 15, 18) + timedelta(days=20 * n) for n in range(PHOTOS)]
        cams.append(store.CameraRecord(
            cam_id=cam_id, site=cam_id, huc4="0101", lat=40.0, lon=-90.0, state="NY", tidal=False,
            times=np.array(times, dtype="datetime64[s]"), names=names, levels=rng.uniform(0, 10, PHOTOS), extra=[]))
    return cams


def measure(cams: list[store.CameraRecord], folder: Path) -> list[dict]:
    """Seconds per step, peak memory and seconds per scored photo of every run in RUNS."""
    found = []
    # A camera with no usable pair of photos is left out of training, so it counts for no steps.
    cameras = len(finetune.PairSampler(cams, 1)) // finetune.PAIRS_PER_CAMERA
    for backbone, size, blocks, steps in RUNS:
        batch = finetune.BATCH_PAIRS[size]
        finetune.PAIRS_PER_CAMERA = math.ceil(steps * batch / cameras)
        steps = math.ceil(cameras * finetune.PAIRS_PER_CAMERA / batch)  # in one epoch
        config = finetune.Config(backbone, size, 1e-5, blocks, epochs=1, augment=True, seed=1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        out = finetune.train(config, cams, folder / f"{backbone}-{size}-{blocks}")
        peak = torch.cuda.max_memory_reserved() / 1024**3
        seconds = store.read_json(out / finetune.RUN_FILE, None)["history"][0]["seconds"]
        method = finetune.FineTuned(out)
        method.predict(cams[0])  # the first photos are slower
        started, scored = time.perf_counter(), 0
        for cam in cams:
            if scored < SCORED:
                scored += len(method.predict(cam))
        found.append(dict(backbone=backbone, size=size, blocks=blocks, batch=batch, steps=steps,
                          step=seconds / steps, peak=peak, score=(time.perf_counter() - started) / scored))
        del method  # or it would still be on the card in the next run
    return found


def hours(line: dict, epochs: float, pairs_per_camera: int) -> float:
    """GPU hours of one Task 11 run: training, then scoring the practice cameras."""
    steps = math.ceil(TRAINING_CAMERAS * pairs_per_camera / line["batch"])
    return (epochs * steps * line["step"] + PRACTICE_PHOTOS * line["score"]) / 3600


def task_11(found: list[dict], pairs_per_camera: int) -> float:
    """GPU hours of all 14 runs, if the slowest choice wins every time."""
    lines = {(line["backbone"], line["size"], line["blocks"]): line for line in found}

    def cost(backbone: str, size: int, blocks: int, epochs: float = EPOCHS) -> float:
        return hours(lines[backbone, size, blocks], epochs, pairs_per_camera)

    largest = {"siglip2": 512, "dinov2": 504}
    first_four = sum(cost(backbone, size, 4) for backbone in largest for size in (224, 448))
    totals = []
    for best, size in largest.items():
        next_four = 2 * cost(best, 448, 4) + 2 * cost(best, 448, 12)
        # Larger photos, no augmentation, half the epochs, double the epochs.
        last_four = sum(cost(best, size, 12, EPOCHS * times) for times in (1, 1, 0.5, 2))
        two_seeds = 2 * cost(best, size, 12, EPOCHS * 2)
        totals.append(first_four + next_four + last_four + two_seeds)
    return max(totals)


def report(found: list[dict], total: float, pairs_per_camera: int, real: bool) -> str:
    photos = ("real photos from training cameras" if real else
              "**made-up photos** (noise, 1280x720 JPEGs), because the real ones weren't available yet.\n"
              "It will be repeated on real training photos before the full run")
    reading = ("Reading and preparing the photos is included." if real else
               "Reading and preparing the photos is included, but they were read over and over, so mostly\n"
               "from memory and not from the disk.")
    rows = [f"| {r['backbone']} | {r['size']} | {r['blocks']} | {r['batch']} | {r['steps']} | {r['step']:.3f} | "
            f"{r['peak']:.1f} | {hours(r, 1, pairs_per_camera) * 60:.0f} | {r['score'] * 1000:.0f} |" for r in found]
    return f"""# How long fine-tuning takes

Measured on {torch.cuda.get_device_name(0)} with {photos}.
{reading} Other programs were running too. Written by `scripts/time_finetuning.py`.

| Model | Photo size | Blocks trained | Pairs per step | Steps timed | Seconds per step | Peak memory, GB | Minutes per epoch* | Scoring, ms per photo |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

\\* With {TRAINING_CAMERAS} training cameras and {pairs_per_camera} pairs per camera, plus scoring the practice
cameras once ({PRACTICE_PHOTOS:,} photos).

Peak memory is what PyTorch held; CUDA itself takes about half a gigabyte more.

## All of Task 11

12 configurations and 2 more seeds of the winner, with {EPOCHS} epochs in a plain one, take **at most about
{total:.0f} GPU hours**. That takes the slowest choice at every turn: the larger photos, every block trained
and twice the epochs win. The limit is 60 hours. {
    "No cut is needed." if total <= 60 else "**This is over the limit, so a cut has to be chosen.**"}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Time fine-tuning on the graphics card.")
    parser.add_argument("--real", action="store_true", help="use training cameras' photos, not made-up ones")
    real = parser.parse_args().real
    pairs_per_camera = finetune.PAIRS_PER_CAMERA
    with tempfile.TemporaryDirectory() as folder:
        cams = store.records("train")[:CAMERAS] if real else made_up_cameras(Path(folder))
        found = measure(cams, Path(folder) / "runs")
    text = report(found, task_11(found, pairs_per_camera), pairs_per_camera, real)
    store.write_atomically(RESULTS, lambda file: file.write(text.encode()))
    print(text)


if __name__ == "__main__":
    main()
