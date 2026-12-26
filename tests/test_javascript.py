"""Runs the JavaScript tests with the Python ones."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
@pytest.mark.parametrize("name", sorted(path.name for path in (ROOT / "tests").glob("*.test.mjs")))
def test_javascript(name):
    done = subprocess.run(["node", "--test", f"tests/{name}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          timeout=120)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
