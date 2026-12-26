"""Runs the project's checks for the pair rule against ex_04.py.

    .venv/Scripts/python -m pytest exercises/test_04.py
"""

import importlib.util
from pathlib import Path

import ex_04

TESTS = Path(__file__).resolve().parents[1] / "tests"

spec = importlib.util.spec_from_file_location("checks_test_game_pairs", TESTS / "test_game_pairs.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
checks.game_pairs = ex_04
globals().update({name: value for name, value in vars(checks).items() if name.startswith("test_")})
