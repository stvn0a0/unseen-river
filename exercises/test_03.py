"""Runs the project's checks for the cutoff against ex_03.py.

    .venv/Scripts/python -m pytest exercises/test_03.py
"""

import importlib.util
from pathlib import Path

import ex_03

TESTS = Path(__file__).resolve().parents[1] / "tests"

spec = importlib.util.spec_from_file_location("checks_test_abstain", TESTS / "test_abstain.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
checks.pick_cutoff, checks.Cutoff = ex_03.pick_cutoff, ex_03.Cutoff
globals().update({name: value for name, value in vars(checks).items() if name.startswith("test_cutoff_")})
