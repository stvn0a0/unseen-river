"""Runs the project's checks for the live record against ex_05.py.

    .venv/Scripts/python -m pytest exercises/test_05.py
"""

import importlib.util
from pathlib import Path

import ex_05

TESTS = Path(__file__).resolve().parents[1] / "tests"

spec = importlib.util.spec_from_file_location("checks_test_live_record", TESTS / "test_live_record.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
checks.daily = ex_05
globals().update({name: value for name, value in vars(checks).items() if name.startswith("test_")})
