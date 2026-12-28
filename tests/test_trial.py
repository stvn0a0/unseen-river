"""The trial's counting, on made-up answers of the two services."""

import importlib.util
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from unseen_river import usgs

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "13_trial.py"
_SPEC = importlib.util.spec_from_file_location("trial", SCRIPT)
trial = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(trial)

NOW = datetime(2026, 12, 28, 19, 30)  # a midday photo's moment
EVENING = datetime(2026, 12, 29, 6, 34)  # when the check looks, almost six hours late
CAMERAS = [dict(cam_id=f"c{n}", site=str(n), series_id=f"s{n}", lon=-90.0) for n in range(4)]


class Client:
    """c0 has a photo and a reading, c1 no reading near it, c2 no photo, c3 gives trouble."""

    requests = 5

    def photo_names(self, cam_id, start, end):
        assert start < datetime(2026, 12, 28, 16) and end == EVENING  # all of the midday is asked for
        if cam_id == "c3":
            raise OSError("no answer")
        return [] if cam_id == "c2" else [f"{cam_id}___{NOW - timedelta(minutes=30):%Y-%m-%dT%H-%M-%SZ}.jpg"]

    def _features(self, collection, **query):
        return [dict(properties=dict(monitoring_location_id=f"USGS-{site}", time_series_id=f"s{site}", value="3.2",
                                     time=f"{NOW - timedelta(minutes=minutes):%Y-%m-%dT%H:%M:%S}+00:00"))
                for site, minutes in (("0", 45), ("1", 240), ("2", 30))]


def test_only_cameras_with_a_photo_and_a_reading_next_to_it_count():
    assert trial.look(Client(), CAMERAS, EVENING) == dict(cameras=4, photos=2, both=1, trouble=1)


def test_a_long_refusal_ends_the_trial_with_a_plain_line(monkeypatch):
    def refuse(*args):
        raise usgs.RateLimited("refused with a 1800 s wait")

    monkeypatch.setattr(trial, "look", refuse)
    with pytest.raises(SystemExit, match="NOT passed.*1800 s"):
        trial.main(["--now", "2026-12-28T19:30"])


def test_it_needs_only_python():
    """GitHub's machine has no numpy: nothing outside the standard library may be imported."""
    done = subprocess.run([sys.executable, "-I", "-S", str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
