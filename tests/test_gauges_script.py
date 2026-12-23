"""The gauge step: what it saves, what it skips and what a second run asks for."""

import importlib.util
import io
import json
import urllib.error
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from unseen_river.usgs import BadReply, Client

SPEC = importlib.util.spec_from_file_location("gauges", Path(__file__).parents[1] / "scripts" / "01_gauges.py")
gauges = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gauges)


class FakeClient:
    """Stands in for usgs.Client. Site 1 is fine, 2 has no series, 3 fails on the network."""

    def __init__(self):
        self.calls = []
        self.requests = 0
        self.broken = {"3"}

    def cameras(self):
        self.calls.append("cameras")
        return [
            dict(camId=f"cam{s}", nwisId=s, createdDate="2024-01-01", hideCam=False, newestImageDT="2026-12-20",
                 lat="40.0", lng="-75.0", stateAbrv="PA")
            for s in "123"
        ]

    def locations(self, sites):
        self.calls.append("locations")
        return {s: dict(site_type="ST-TS", huc="020401") for s in sites}

    def level_series(self, site):
        self.calls.append(f"series {site}")
        if site == "2":
            return []
        return [dict(id="b", begin="2019-01-01", end="2026-12-20", kind="Points", primary=True, huc=None)]

    def readings(self, site, series_id, start, end):
        self.calls.append(f"readings {site}")
        if site in self.broken:
            raise OSError("network down")
        return [(datetime(2026, 5, 1, 12, 0), 3.5)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_saves_skips_with_a_reason_and_leaves_failures_for_next_time(tmp_path):
    client = FakeClient()
    assert gauges.run(client, tmp_path, {}) == 1
    saved = read(tmp_path / "sites.json")
    assert saved == [dict(site="1", cam_id="cam1", series_id="b", huc="020401", huc_from=None,
                          lat=40.0, lon=-75.0, state="PA", tidal=True)]
    record = np.load(tmp_path / "gauges" / "1.npz")
    assert record["time"][0] == np.datetime64("2026-05-01T12:00:00") and record["level"].tolist() == [3.5]
    assert read(tmp_path / "skipped.json") == {"2": dict(cam_id="cam2", reason="no current water-level series")}

    again = FakeClient()
    again.broken = set()
    assert gauges.run(again, tmp_path, {}) == 0
    assert again.calls == ["locations", "series 3", "readings 3"]

    done = FakeClient()
    assert gauges.run(done, tmp_path, {}) == 0
    assert done.calls == []


def test_a_kill_leaves_no_half_written_site(tmp_path, monkeypatch):
    real = np.savez

    def die_midway(file, **arrays):
        file.write(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez", die_midway)
    with pytest.raises(KeyboardInterrupt):
        gauges.run(FakeClient(), tmp_path, {})
    assert not list((tmp_path / "gauges").glob("*.npz"))
    monkeypatch.setattr(np, "savez", real)
    client = FakeClient()
    client.broken = set()
    assert gauges.run(client, tmp_path, {}) == 0
    assert sorted(r["site"] for r in read(tmp_path / "sites.json")) == ["1", "3"]


def test_missing_basin_code_comes_from_the_nearest_gauge(tmp_path):
    class NoBasin(FakeClient):
        def locations(self, sites):
            return {s: dict(site_type="ST", huc=None) for s in sites}

        def nearest_basin(self, lat, lon):
            return ("99", "020402") if self.near else None

    client = NoBasin()
    client.near, client.broken = True, set()
    gauges.run(client, tmp_path / "a", {})
    record = read(tmp_path / "a" / "sites.json")[0]
    assert (record["huc"], record["huc_from"], record["tidal"]) == ("020402", "99", False)

    client = NoBasin()
    client.near, client.broken = False, set()
    gauges.run(client, tmp_path / "b", {})
    assert read(tmp_path / "b" / "skipped.json")["1"]["reason"] == "no basin code"


def test_gives_up_after_five_failures_in_a_row(tmp_path):
    class Down(FakeClient):
        def cameras(self):
            return [dict(super().cameras()[0], camId=f"cam{i}", nwisId=str(i)) for i in range(10, 20)]

        def level_series(self, site):
            self.calls.append(f"series {site}")
            raise OSError("network down")

    client = Down()
    assert gauges.run(client, tmp_path, {}) == 5
    assert sum(call.startswith("series") for call in client.calls) == 5
    assert not (tmp_path / "skipped.json").exists()


def test_readings_are_fetched_past_the_last_local_afternoon(tmp_path):
    class Spy(FakeClient):
        def readings(self, site, series_id, start, end):
            self.span = start, end
            return super().readings(site, series_id, start, end)

    client = Spy()
    gauges.run(client, tmp_path, {})
    assert client.span == (datetime(2025, 6, 15), datetime(2026, 12, 17))
    assert (client.span[1] - client.span[0]).days == 2 * 275


def test_a_kill_between_the_readings_and_the_record_collects_the_site_again(tmp_path, monkeypatch):
    real = gauges.write_json

    def die_at_record(path, value):
        if path.name == "sites.json":
            raise KeyboardInterrupt
        real(path, value)

    monkeypatch.setattr(gauges, "write_json", die_at_record)
    with pytest.raises(KeyboardInterrupt):
        gauges.run(FakeClient(), tmp_path, {})
    assert (tmp_path / "gauges" / "1.npz").exists()
    monkeypatch.setattr(gauges, "write_json", real)
    client = FakeClient()
    client.broken = set()
    assert gauges.run(client, tmp_path, {}) == 0
    assert "readings 1" in client.calls
    assert sorted(r["site"] for r in read(tmp_path / "sites.json")) == ["1", "3"]


def gauge_reply(*properties, **extra):
    return json.dumps({"features": [{"properties": p} for p in properties], "links": [], **extra}).encode()


class OddReplies(FakeClient):
    """A real Client's parsing for site 1's readings, with the given reply."""

    def __init__(self, answer):
        super().__init__()
        self.broken = set()
        self.answer = answer

    def readings(self, site, series_id, start, end):
        if site != "1":
            return super().readings(site, series_id, start, end)

        def get(url):
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        return Client(get=get).readings(site, series_id, start, end)


@pytest.mark.parametrize("answer", [
    gauge_reply(dict(time_series_id="b", value="Ice", time="2026-05-01T12:00:00+00:00")),
    b'{"links": []}',
    b'{"features": []}',
    b"<html>busy</html>",
    EOFError("cut"),
])
def test_an_odd_reply_fails_that_site_only(tmp_path, answer):
    assert gauges.run(OddReplies(answer), tmp_path, {}) == 1
    assert [r["site"] for r in read(tmp_path / "sites.json")] == ["3"]
    assert "1" not in read(tmp_path / "skipped.json")
    assert not (tmp_path / "gauges" / "1.npz").exists()


def test_an_odd_location_reply_is_asked_again(tmp_path):
    class OddOnce(FakeClient):
        def locations(self, sites):
            if "locations" not in self.calls:
                self.calls.append("locations")
                raise BadReply("odd")
            return super().locations(sites)

    client = OddOnce()
    client.broken = set()
    assert gauges.run(client, tmp_path, {}) == 0


def test_permanent_client_errors_are_listed_and_do_not_stop_the_run(tmp_path):
    class Refused(FakeClient):
        bad = True

        def cameras(self):
            return [dict(super().cameras()[0], camId=f"cam{i}", nwisId=str(i)) for i in range(10, 18)]

        def level_series(self, site):
            if self.bad:
                self.calls.append(f"series {site}")
                raise urllib.error.HTTPError("u", 400, "Bad Request", {}, io.BytesIO())
            return super().level_series(site)

    client = Refused()
    assert gauges.run(client, tmp_path, {}) == 8
    failed = read(tmp_path / "failed.json")
    assert len(failed) == 8 and "400" in failed["10"]["reason"] and failed["10"]["cam_id"] == "cam10"
    assert not (tmp_path / "skipped.json").exists()

    client.bad = False
    assert gauges.run(client, tmp_path, {}) == 0
    assert read(tmp_path / "failed.json") == {}
    assert len(read(tmp_path / "sites.json")) == 8
