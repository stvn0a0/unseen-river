import gzip
import io
import json
import urllib.error
from datetime import datetime
from urllib.parse import parse_qs, urlsplit

import pytest

from unseen_river.usgs import Client, RateLimited, pick_series, select_candidates

START = datetime(2025, 12, 15)
ACTIVE = datetime(2026, 12, 1)
END = datetime(2026, 12, 15)


def reply(rows, next_url=None):
    """A `continuous` reply holding (series id, value, minute) rows."""
    features = [
        {"properties": {"time_series_id": series, "value": value, "time": f"2026-05-01T12:{minute:02d}:00+00:00"}}
        for series, value, minute in rows
    ]
    links = [{"rel": "next", "href": next_url}] if next_url else []
    return json.dumps({"features": features, "links": links}).encode()


def refusal(url, wait):
    return urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": str(wait)}, io.BytesIO())


class FakeGet:
    """Answers with the given replies in turn and remembers the URLs asked for."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        answer = self.replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_picks_current_primary_series():
    old = dict(id="a", begin="2015-06-12", end="2018-11-14", kind="Points", primary=True)
    now = dict(id="b", begin="2019-01-01", end="2026-12-20", kind="Points", primary=True)
    peak = dict(id="c", begin="2015-01-01", end="2026-12-20", kind="Water Year", primary=True)
    assert pick_series([old, peak, now], START, ACTIVE)["id"] == "b"
    assert pick_series([old, peak], START, ACTIVE) is None


def test_series_must_be_primary_dated_and_started_in_time():
    good = dict(id="a", begin="2019-01-01T00:00:00+00:00", end="2026-12-01T00:00:00+00:00", kind="Points", primary=True)
    assert pick_series([good], START, ACTIVE)["id"] == "a"
    for change in (dict(primary=False), dict(begin="2025-12-16"), dict(end="2026-11-30"), dict(begin=None), dict(end=None)):
        assert pick_series([good | change], START, ACTIVE) is None


def test_level_series_reads_the_service_field_names():
    properties = dict(id="b", begin_utc="2019-01-01T00:00:00+00:00", end_utc="2026-12-20T00:00:00+00:00",
                      computation_period_identifier="Points", primary="Primary", hydrologic_unit_code="020401")
    other = properties | dict(id="c", primary="Secondary")
    body = json.dumps({"features": [{"properties": properties}, {"properties": other}], "links": []}).encode()
    series = Client(get=FakeGet(body)).level_series("1")
    assert series[0] == dict(id="b", begin="2019-01-01T00:00:00+00:00", end="2026-12-20T00:00:00+00:00",
                             kind="Points", primary=True, huc="020401")
    assert series[1]["primary"] is False


def test_readings_drop_missing_values_and_other_series():
    rows = [("b", "3.5", 0), ("b", "-999999", 15), ("b", None, 30), ("a", "9.9", 45)]
    client = Client(get=FakeGet(reply(rows), reply([])))
    assert [level for _, level in client.readings("1", "b", START, END)] == [3.5]


def test_readings_ask_in_275_day_windows_and_count_a_shared_instant_once():
    get = FakeGet(reply([("b", "1.0", 0)]), reply([("b", "1.0", 0)]))
    out = Client(get=get).readings("1", "b", datetime(2025, 6, 15), END)
    assert out == [(datetime(2026, 5, 1, 12, 0), 1.0)]
    assert [parse_qs(urlsplit(url).query)["time"][0] for url in get.urls] == [
        "2025-06-15T00:00:00Z/2026-03-17T00:00:00Z",
        "2026-03-17T00:00:00Z/2026-12-15T00:00:00Z",
    ]


def test_follows_next_page():
    get = FakeGet(reply([("b", "1", 0), ("b", "2", 15)], "https://next.example/2"), reply([("b", "3", 30), ("b", "4", 45)]))
    out = Client(get=get).readings("1", "b", datetime(2026, 4, 1), datetime(2026, 6, 1))
    assert len(out) == 4
    assert get.urls[1] == "https://next.example/2"


def test_429_waits_as_asked_then_retries():
    sleeps = []
    client = Client(get=FakeGet(refusal("u", 50), b"ok"), sleep=sleeps.append)
    assert client.download("u") == b"ok"
    assert sleeps == [65]
    assert client.requests == 2


def test_429_longer_than_the_allowed_wait_stops():
    sleeps = []
    client = Client(get=FakeGet(refusal("u", 1200)), sleep=sleeps.append, max_wait=300)
    with pytest.raises(RateLimited):
        client.download("u")
    assert sleeps == []


def test_network_errors_are_retried_then_raised():
    sleeps = []
    client = Client(get=FakeGet(OSError("down"), gzip.BadGzipFile("cut"), b"ok"), sleep=sleeps.append)
    assert client.download("u") == b"ok"
    client = Client(get=FakeGet(OSError("down"), OSError("down"), OSError("down")), sleep=sleeps.append)
    with pytest.raises(OSError):
        client.download("u")


def test_client_error_is_not_retried():
    error = urllib.error.HTTPError("u", 404, "Not Found", {}, io.BytesIO())
    get = FakeGet(error)
    with pytest.raises(urllib.error.HTTPError):
        Client(get=get, sleep=lambda s: None).download("u")
    assert len(get.urls) == 1


def test_a_full_photo_list_is_asked_again_in_halves():
    full = json.dumps(["x"] * 3).encode()
    get = FakeGet(full, json.dumps(["a", "b"]).encode(), json.dumps(["b", "c"]).encode())
    client = Client(get=get, photo_limit=3)
    assert client.photo_names("cam", datetime(2026, 1, 1), datetime(2026, 1, 3)) == ["a", "b", "c"]
    assert parse_qs(urlsplit(get.urls[2]).query)["after"] == ["2026-01-02T00:00:00Z"]


def camera(cam_id, site, created="2024-01-01T00:00:00.000Z", hidden=False,
           newest="2026-12-20T12:00:00.000Z"):
    return dict(camId=cam_id, nwisId=site, createdDate=created, hideCam=hidden, newestImageDT=newest)


def test_one_visible_old_enough_live_camera_per_site():
    cameras = [
        camera("hidden", "1", "2020-01-01", hidden=True),
        camera("newer", "1", "2024-05-01"),
        camera("older", "1", "2023-05-01"),
        camera("late", "2", "2025-12-15T00:00:00.000Z"),
        camera("no-site", None),
        camera("dead", "3", newest="2026-11-30T23:59:59.000Z"),
        camera("no-photos", "4", newest=None),
        camera("just-live", "5", newest="2026-12-01T00:00:00.000Z"),
    ]
    assert sorted(c["camId"] for c in select_candidates(cameras, {})) == ["just-live", "older"]


def test_pilot_camera_wins_and_falls_back_to_oldest():
    cameras = [camera("older", "1", "2023-01-01"), camera("pilot", "1", "2024-01-01"), camera("other", "2")]
    chosen = select_candidates(cameras, {"1": "pilot", "2": "gone"})
    assert sorted(c["camId"] for c in chosen) == ["other", "pilot"]


def test_a_dead_camera_never_hides_a_live_one_at_the_same_gauge():
    cameras = [camera("dead", "1", "2022-01-01", newest="2025-03-01"), camera("live", "1", "2024-01-01")]
    assert [c["camId"] for c in select_candidates(cameras, {})] == ["live"]


def test_a_dead_pilot_camera_gives_way_to_the_oldest_live_one():
    cameras = [
        camera("dead-pilot", "1", "2022-01-01", newest="2026-10-01"),
        camera("newer", "1", "2024-05-01"),
        camera("older", "1", "2023-05-01"),
    ]
    assert [c["camId"] for c in select_candidates(cameras, {"1": "dead-pilot"})] == ["older"]


def test_order_is_fixed_and_does_not_depend_on_the_catalog_order():
    cameras = [camera(f"c{i}", f"{i:02d}") for i in range(30)]
    order = [c["nwisId"] for c in select_candidates(cameras, {})]
    assert order == [c["nwisId"] for c in select_candidates(cameras[::-1], {})]
    assert order != sorted(order)
