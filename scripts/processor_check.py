"""Does the model answer the same on a normal processor as on the graphics card?

The live record runs on GitHub's machines, which have no graphics card. This
scores every 8th photo of each practice camera on the processor, and compares
with the card's scores of the same photos, saved by the fresh rehearsal. Writes
results/practice/processor.md.

    .venv/Scripts/python.exe -u scripts/processor_check.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from unseen_river import finetune, store
from unseen_river.baselines import local_day_of_year
from unseen_river.score import close_date_mask, rank_agreement

EVERY = 8  # photos
MOST_LOST = 0.01  # of the close-date score
CARD = store.DATA / "rehearsal" / "fresh" / "steps" / "predictions-finetuned.json"
OUT = Path(__file__).resolve().parents[1] / "results" / "practice" / "processor.md"


def main() -> None:
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x40)  # idle: other work goes first
    decision = json.loads((store.ROOT / "results" / "practice" / "decision.json").read_bytes())
    model = finetune.FineTuned(store.ROOT / decision["run"], device="cpu")
    card, scores, apart, photos, began = json.loads(CARD.read_bytes())["result"], [], [], 0, time.time()
    for cam in store.records("practice"):
        use = np.arange(0, len(cam.names), EVERY)
        on_card = np.array(card[cam.cam_id])[use]
        some = store.CameraRecord(**{**vars(cam), "times": cam.times[use], "names": [cam.names[k] for k in use],
                                     "levels": cam.levels[use]})
        here = np.asarray(model.predict(some), dtype=float)
        close = close_date_mask(local_day_of_year(some.times, some.lon))
        scores.append([rank_agreement(found, some.levels, close) for found in (on_card, here)])
        apart.append(np.abs(here - on_card))
        photos += len(use)
        print(f"{len(scores)}: {cam.cam_id} card {scores[-1][0]:.3f} processor {scores[-1][1]:.3f} "
              f"largest difference {apart[-1].max():.3f}  {(time.time() - began) / photos:.2f} s a photo", flush=True)
    medians = np.nanmedian(np.array(scores, dtype=float), axis=0)
    lost = medians[0] - medians[1]
    apart = np.concatenate(apart)
    OUT.write_text(f"""# On a normal processor

The live record runs without a graphics card. {photos} photos of the {len(scores)} practice cameras, every {EVERY}th, were
scored both ways.

| | Graphics card | Processor |
|---|---|---|
| Close-date score, median over cameras | {medians[0]:+.4f} | {medians[1]:+.4f} |

The processor loses {lost:+.4f}. The limit is {MOST_LOST}: **{"passed" if lost <= MOST_LOST else "NOT passed"}**. One photo's
score differs by {np.median(apart):.3f} typically and {apart.max():.3f} at most, where a gap of 5 makes the model 73% sure.
These scores are on few photos per camera, so only the comparison means something.
""", encoding="utf-8", newline="\n")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
