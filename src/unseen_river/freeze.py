"""The checksums of everything the final test uses, taken once, before it.

scripts/freeze.py writes them to rules/FREEZE.txt after a rehearsal has passed.
The rules, the split and the scoring code are in rules/LOCK.txt (lock.py).
"""

import json
from pathlib import Path

from unseen_river import finetune, lock

FREEZE_FILE = "rules/FREEZE.txt"
FITTED = ("season", "season_near", "brightness", "small_layer")  # water amount has nothing fitted
SIMPLE = "results/practice/simple.json"
DECISION = "results/practice/decision.json"
RULE = "rules/abstain.json"


def fitted_file(root: Path, method: str) -> Path:
    """Where scripts/06d_fit.py saves a fitted method."""
    return root / "data" / "fitted" / f"{method}.npz"


def names(root: Path) -> list[str]:
    """The files to freeze. Raises FileNotFoundError if the decision or the run it names is missing."""
    run = root / json.loads((root / DECISION).read_bytes())["run"]
    found = [run / finetune.RUN_FILE, finetune.saved_weights(run), *(fitted_file(root, name) for name in FITTED),
             *(root / name for name in (SIMPLE, DECISION, RULE, "scripts/07_final_test.py")),
             *(root / "src" / "unseen_river").rglob("*.py")]
    return sorted(path.relative_to(root).as_posix() for path in found)


def listing(root: Path) -> str:
    """What FREEZE.txt holds, or would hold now. Raises FileNotFoundError if a file is missing."""
    return lock.listing(root, names(root))


def check(root: Path) -> None:
    """Raise lock.LockBroken unless everything is as it was frozen."""
    if not (root / FREEZE_FILE).exists():
        raise lock.LockBroken(f"{FREEZE_FILE} is missing: run scripts/freeze.py")
    try:
        wanted = names(root)
    except FileNotFoundError as error:
        raise lock.LockBroken(f"{error.filename} is missing") from error
    lock.check_listing(root, FREEZE_FILE, wanted)
