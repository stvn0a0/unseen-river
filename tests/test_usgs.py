import gzip
import io
import json
import urllib.error
import zlib
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from urllib.parse import parse_qs, urlsplit

import pytest

from unseen_river.usgs import BadReply, Client, RateLimited, pick_series, select_candidates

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


def test_an_outage_of_a_few_minutes_is_sat_out(capsys):
    sleeps = []
    error = urllib.error.HTTPError("u", 503, "Unavailable", {}, io.BytesIO())
    client = Client(get=FakeGet(*[OSError("down")] * 8, error, b"ok"), sleep=sleeps.append)
    assert client.download("u") == b"ok"
    assert sleeps == [3, 6, 12, 24, 48, 96, 192, 300, 300]
    assert len(capsys.readouterr().out.splitlines()) == len(sleeps)


@pytest.mark.parametrize("call", [
    lambda client: client.download("u"),
    lambda client: client.cameras(),
    lambda client: client.locations(["1"]),
])
def test_gives_up_only_after_an_hour_of_waiting(call):
    sleeps = []
    client = Client(get=FakeGet(*[OSError("down")] * 30), sleep=sleeps.append)
    with pytest.raises(OSError):
        call(client)
    assert 3600 <= sum(sleeps) < 3900
    assert max(sleeps) == 300


@pytest.mark.parametrize("error", [gzip.BadGzipFile("bad"), EOFError("cut"), zlib.error("bad")])
def test_corrupt_gzip_is_a_bad_reply_at_once(error):
    sleeps = []
    with pytest.raises(BadReply):
        Client(get=FakeGet(error), sleep=sleeps.append).download("u")
    assert sleeps == []


@pytest.mark.parametrize("body", [b"<html>", b"{}", b"[]", b'[{"message": "no"}]'])
def test_an_odd_camera_list_is_a_bad_reply(body):
    with pytest.raises(BadReply):
        Client(get=FakeGet(body)).cameras()


def test_retry_after_may_be_a_date():
    sleeps = []
    later = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=100), usegmt=True)
    Client(get=FakeGet(refusal("u", later), b"ok"), sleep=sleeps.append).download("u")
    assert 112 <= sleeps[0] <= 116


def places(*sites):
    """A monitoring-locations reply holding (site, basin code, longitude) places."""
    features = [
        {"properties": {"monitoring_location_number": site, "hydrologic_unit_code": huc},
         "geometry": {"coordinates": [x, 40.0]}}
        for site, huc, x in sites
    ]
    return json.dumps({"features": features, "links": []}).encode()


def test_basin_search_widens_until_it_finds_a_gauge():
    get = FakeGet(places(), places(("1", None, -75.0)), places(("far", "02", -76.0), ("near", "03", -75.5)))
    assert Client(get=get).nearest_basin(40.0, -75.0) == ("near", "03")
    widths = [parse_qs(urlsplit(url).query)["bbox"][0].split(",")[0] for url in get.urls]
    assert widths == ["-75.15000", "-75.50000", "-76.50000"]


def test_no_gauge_with_a_basin_code_within_the_widest_box():
    get = FakeGet(places(), places(), places())
    assert Client(get=get).nearest_basin(40.0, -75.0) is None
    assert len(get.urls) == 3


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


@pytest.mark.parametrize("body", [b"{}", b'"a.jpg"', b"null", b"[1]", b'[{"message": "no"}]', b'["a.jpg", null]'])
def test_an_odd_photo_list_is_a_bad_reply(body):
    with pytest.raises(BadReply):
        Client(get=FakeGet(body)).photo_names("cam", datetime(2026, 1, 1), datetime(2026, 1, 3))
