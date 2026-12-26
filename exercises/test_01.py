"""Runs the project's checks for the score and the split against ex_01.py.

    .venv/Scripts/python -m pytest exercises/test_01.py
"""

import importlib.util
from pathlib import Path

import ex_01
import pytest

TESTS = Path(__file__).resolve().parents[1] / "tests"
# The project's test files, and what each takes from the module it tests.
CHECKS = {
    "test_score.py": ("rank_agreement", "close_date_mask", "pairs_right", "basin_range"),
    "test_split.py": ("make_split", "level_change"),
}

for file, names in CHECKS.items():
    spec = importlib.util.spec_from_file_location(f"checks_{Path(file).stem}", TESTS / file)
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    for name in names:
        setattr(checks, name, getattr(ex_01, name))
    globals().update({name: value for name, value in vars(checks).items() if name.startswith("test_")})


def test_the_final_test_is_locked_until_unlocked():
    ex_01.check_unlocked("train")
    ex_01.check_unlocked("practice")
    with pytest.raises(ex_01.FinalTestLocked):
        ex_01.check_unlocked("final")
    ex_01.unlock_final()
    ex_01.check_unlocked("final")
