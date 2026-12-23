"""Runs the project's checks for the loss against ex_02.py.

    .venv/Scripts/python -m pytest exercises/test_02.py
"""

import importlib.util
from pathlib import Path

import ex_02

TESTS = Path(__file__).resolve().parents[1] / "tests"

spec = importlib.util.spec_from_file_location("checks_test_finetune", TESTS / "test_finetune.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
checks.pair_loss = ex_02.pair_loss
globals().update({name: value for name, value in vars(checks).items() if name.startswith("test_loss_")})
