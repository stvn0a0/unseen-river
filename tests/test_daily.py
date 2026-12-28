"""What the daily check looks up: each camera's photo of the day and the gauge reading next to it."""

import json
import urllib.parse
from datetime import datetime, timedelta

import pytest

from unseen_river import daily, usgs

NOW = datetime(2026, 12, 28, 19, 30)  # UTC; about 13:30 by the sun at 90 degrees west


def named(*times):
    return [f"cam___{time:%Y-%m-%dT%H-%M-%SZ}.jpg" for time in times]


EVENING = datetime(2026, 12, 29, 2, 17)  # UTC, when the check should start: December 28 at every camera


def test_the_newest_midday_photo_is_taken():
    names = named(NOW - timedelta(hours=26), NOW - timedelta(hours=3), NOW - timedelta(minutes=20), NOW,
                  NOW + timedelta(hours=3))
    assert daily.photo_of_the_day(names + ["odd.jpg"], -90.0, EVENING) == (NOW, names[3])


@pytest.mark.parametrize("time, lon", [
    (datetime(2026, 12, 28, 15, 59), -90.0),  # 9:59 by the sun
    (datetime(2026, 12, 28, 19, 10), -60.0),  # 15:10
    (datetime(2026, 12, 27, 19, 0), -90.0),  # the day before
])
def test_no_photo_from_another_time_of_day_or_another_day(time, lon):
    assert daily.photo_of_the_day(named(time), lon, EVENING) is None


@pytest.mark.parametrize("late", [0, 3, 6, 9, 14, 19])
@pytest.mark.parametrize("lon", [-68.0, -90.0, -124.2])
def test_a_late_start_still_finds_the_same_day(late, lon):
    """GitHub starts scheduled runs hours late. On December 27 it was almost six."""
    noon = datetime(2026, 12, 28, 12) - timedelta(hours=lon / 15)
    names = named(noon - timedelta(days=1), noon, noon + timedelta(days=1))
    assert daily.photo_of_the_day(names, lon, EVENING + timedelta(hours=late)) == (noon, names[1])


def test_a_day_counts_once_its_readings_are_in():
    """Readings arrive up to an hour and a half after they are taken, so a midday isn't over at 3 PM."""
    sun_time = lambda hour, minute: datetime(2026, 12, 28, hour, minute) + timedelta(hours=6)  # at 90 degrees west
    assert f"{daily.finished_day(-90.0, sun_time(16, 59))}" == "2026-12-27"
    assert f"{daily.finished_day(-90.0, sun_time(17, 0))}" == "2026-12-28"


def test_the_reading_next_to_the_photo_is_at_most_30_minutes_away():
    readings = [(NOW - timedelta(minutes=45), 1.0), (NOW - timedelta(minutes=30), 2.0), (NOW + timedelta(minutes=31), 3.0)]
    assert daily.level_at(NOW, readings) == 2.0
    assert daily.level_at(NOW + timedelta(minutes=1), readings) == 3.0  # nearer: 30 minutes against 31
    assert daily.level_at(NOW - timedelta(hours=2), readings) is None
    assert daily.level_at(NOW, []) is None


class Service:
    """A gauge service that answers for the sites it is asked about, two items a page."""

    def __init__(self, items):
        self.items, self.urls = items, []

    def __call__(self, url):
        self.urls.append(url)
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        wanted = [item for item in self.items if item["monitoring_location_id"] in query["monitoring_location_id"].split(",")]
        at = int(query.get("offset", 0))
        links = [dict(rel="next", href=f"{url.split('&offset')[0]}&offset={at + 2}")] if at + 2 < len(wanted) else []
        return json.dumps(dict(features=[dict(properties=item) for item in wanted[at:at + 2]], links=links)).encode()


def item(site, series, value, minutes=0):
    return dict(monitoring_location_id=f"USGS-{site}", time_series_id=series, value=value,
                time=f"{NOW - timedelta(minutes=minutes):%Y-%m-%dT%H:%M:%S}+00:00")


def test_many_gauges_are_asked_at_once():
    service = Service([item("1", "s1", "4.5"), item("2", "s2", "7.25"), item("2", "other", "99"), item("3", "s3", None),
                       item("1", "s1", "4.4", 15), item("1", "s1", "-999999", 30)])
    found = daily.readings_of(usgs.Client(get=service), {"1": "s1", "2": "s2", "3": "s3"}, NOW - timedelta(hours=1), NOW,
                              at_once=2)
    assert found == {"1": [(NOW - timedelta(minutes=15), 4.4), (NOW, 4.5)], "2": [(NOW, 7.25)], "3": []}
    first = urllib.parse.parse_qs(urllib.parse.urlsplit(service.urls[0]).query)
    assert first["monitoring_location_id"] == ["USGS-1,USGS-2"] and first["parameter_code"] == ["00065"]
    assert len(service.urls) == 4  # three pages for two sites, one for the third
