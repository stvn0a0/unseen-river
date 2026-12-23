"""Step 6c: fit "cannot tell" on the practice cameras.

Scores the close-date pairs of the practice cameras with the model that ships
(step 6), fits how a gap between two scores becomes a probability and where to
stop answering, and writes rules/abstain.json. It never asks for the final-test
cameras. Commit that file: the final test and the game use it as it is. Run it
after step 6:

    .venv/Scripts/python.exe scripts/06c_abstain.py

It needs the graphics card with 12 GB free.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from unseen_river import abstain, store

# Step 6b knows which model ships and refuses a decision that is out of date.
_SPEC = importlib.util.spec_from_file_location("shortcut_step", Path(__file__).with_name("06b_shortcuts.py"))
shortcut_step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(shortcut_step)

BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def calibration_table(prob: np.ndarray, right: np.ndarray, weights: np.ndarray) -> str:
    """For pairs grouped by the probability they were given: how sure on average, and how often right."""
    lines = ["| Probability | Pairs | Average probability | Right |", "|---|---|---|---|"]
    for low, high in zip(BINS, BINS[1:]):
        inside = (prob >= low) & ((prob < high) if high < 1 else (prob <= high))
        found = (f"{np.average(prob[inside], weights=weights[inside]):.0%} | "
                 f"{np.average(right[inside], weights=weights[inside]):.0%} |" if inside.any() else "| |")
        lines.append(f"| {low * 100:.0f} to {high:.0%} | {inside.sum()} | {found}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Fit \"cannot tell\" on the practice cameras.").parse_args(argv)
    decision, settings, train, practice = shortcut_step.current_decision()
    model, called = shortcut_step.shipping_model(decision, settings, train)
    name = abstain.model_id(decision, settings)
    preds = [model.predict(cam) if cam.names else np.empty(0) for cam in practice]
    gaps, right, weights, cameras = abstain.camera_pairs(practice, preds)

    scale = abstain.fit_scale(gaps, right, weights)
    prob = abstain.probability(gaps, scale)
    cutoff = abstain.pick_cutoff(prob, right, weights=weights)
    reached = cutoff.accuracy >= abstain.TARGET - abstain.ROUNDING
    path = store.ROOT / "rules" / "abstain.json"
    store.write_json(path, dict(
        model=name, scale=scale, cutoff=cutoff.value, answered=cutoff.answered, accuracy=cutoff.accuracy,
        target=abstain.TARGET, floor=abstain.FLOOR, reached=reached, pairs=len(gaps), cameras=cameras))

    print(f"{called}: {len(gaps)} close-date pairs from {cameras} cameras, each camera counting the same.\n")
    print(calibration_table(prob, right, weights))
    print(f"\nScale {scale:.4g}. It answers {cutoff.answered * 100:.0f} of 100 pairs (cutoff {cutoff.value:.1%}) "
          f"and is right on {cutoff.accuracy * 100:.0f} of 100 of those.")
    if cutoff.answered < abstain.FLOOR:
        print(f"Equal scores leave less than {abstain.FLOOR * 100:.0f} of 100 pairs to answer: "
              "it answers every pair whose two scores differ.")
    elif not reached:
        print(f"The target of {abstain.TARGET * 100:.0f} of 100 right was not reached: it answers the share "
              f"nearest {abstain.FLOOR * 100:.0f} of 100 from above.")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
