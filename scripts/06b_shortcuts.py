"""Step 6b: check the model that would ship for shortcuts, on the practice cameras.

Reads which model ships from results/practice/decision.json (step 6), scores the
practice cameras painted over, with captions left in and without snowy photos,
and writes results/practice/shortcuts.md, with the result of the check by eye from
results/practice/snow_check.json if that is there. It never asks for the
final-test cameras. Run it after step 6 and after the snow flag has been checked by eye
(scripts/snow_sheet.py):

    .venv/Scripts/python.exe scripts/06b_shortcuts.py

It needs the graphics card with 12 GB free.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

from unseen_river import finetune, shortcuts, small_layer, store


def _script(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Step 5 has the checks to pass before any fitting, the lock among them, and step 6
# says what its decision was made from.
simple_step = _script("simple_step", "05_practice.py")
tune = _script("tune", "06_tune.py")

RESULTS = Path(__file__).resolve().parents[1] / "results" / "practice"


def saved(name: str, step: str) -> dict:
    found = store.read_json(RESULTS / name, None)
    if found is None:
        sys.exit(f"{RESULTS / name} is missing: run scripts/{step} first.")
    return found


def eye_check() -> dict | None:
    """The check of the snow flag by eye from snow_check.json, or None if there is no file.

    Stops with a message if the file can't be what was meant.
    """
    path = RESULTS / "snow_check.json"
    if not path.exists():
        return None

    def stop(why: str):
        sys.exit(f'{path}: {why}. It must hold {{"right": N, "shown": M, "threshold": T}}.')

    try:
        check = store.read_json(path, None)
    except ValueError as error:
        stop(f"not valid JSON ({error})")
    if not isinstance(check, dict):
        stop("it must hold one object with three keys")
    keys = {"right", "shown", "threshold"}
    wrong = [f"{what} {', '.join(sorted(names))}"
             for what, names in (("missing", keys - set(check)), ("unknown", set(check) - keys)) if names]
    if wrong:
        stop("; ".join(wrong))
    right, shown, threshold = check["right"], check["shown"], check["threshold"]
    if not (type(right) is int and type(shown) is int and 0 <= right <= shown and 0 < shown <= shortcuts.FULL_SHEET):
        stop(f"right and shown must be whole numbers, with right at most shown and shown "
             f"from 1 to {shortcuts.FULL_SHEET}")
    if type(threshold) not in (int, float):
        stop("threshold must be a number")
    return check


def shipping_model(decision: dict, settings: dict, train: list) -> tuple[object, str]:
    """The model that would ship, ready to score, and what to call it."""
    if decision["ships"] == "finetuned":
        return (finetune.FineTuned(store.DATA.parent / decision["run"]),
                f"The fine-tuned model ({decision['run']})")
    model = small_layer.SmallLayer(**settings)
    model.fit(train)
    return model, f"The small layer ({settings['backbone']} at {settings['size']}, penalty {settings['penalty']:g})"


def current_decision() -> tuple[dict, dict, list, list]:
    """Step 6's decision, the small layer's settings, and the training and practice cameras.

    Stops with a message if the decision was made from other settings or cameras.
    """
    decision = saved("decision.json", "06_tune.py")
    settings = saved("simple.json", "05_practice.py")["settings"]
    train, practice = simple_step.load()
    if decision.get("inputs") != tune.decision_inputs(RESULTS / "simple.json", train, practice):
        sys.exit(f"{RESULTS / 'decision.json'} does not belong to the current simple.json and cameras: "
                 "run scripts/06_tune.py again.")
    return decision, settings, train, practice


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Check the shipping model for shortcuts.").parse_args(argv)
    checked_by_eye = eye_check()  # first, so that a typo doesn't cost a scoring run
    decision, settings, train, practice = current_decision()
    missing = sum(not store.photo_path(cam.cam_id, name, masked=False).exists()
                  for cam in practice for name in cam.names)
    if missing:
        sys.exit(f"{missing} practice photo{' has' if missing == 1 else 's have'} no original: "
                 "run scripts/04_photos.py download.")

    model, called = shipping_model(decision, settings, train)
    scores, tags = shortcuts.check_cameras(model, practice)
    text = shortcuts.report_text(scores, tags, f"{called}, the model that would ship, "
                                 f"on {len(practice)} practice cameras.",
                                 checked_by_eye)
    path = RESULTS / "shortcuts.md"
    store.write_atomically(path, lambda file: file.write(text.encode()))
    print(f"{text}\nWrote {path}")


if __name__ == "__main__":
    main()
