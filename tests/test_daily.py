"""What the daily check looks up: each camera's photo of the day and the gauge reading next to it."""

import json
import urllib.parse
from datetime import datetime, timedelta

import pytest

from unseen_river import daily, usgs

NOW = datetime(2026, 12, 28, 19, 30)  # UTC; about 13:30 by the sun at 90 degrees west


def named(*times):
    return [f"cam___{time:%Y-%m-%dT%H-%M-%SZ}.jpg" for time in times]


def test_the_newest_photo_of_today_around_midday_is_taken():
    names = named(NOW - timedelta(hours=26), NOW - timedelta(hours=3), NOW - timedelta(minutes=20), NOW - timedelta(minutes=5))
    assert daily.photo_of_the_day(names + ["odd.jpg"], -90.0, NOW) == (NOW - timedelta(minutes=5), names[3])


@pytest.mark.parametrize("time, lon", [
    (datetime(2026, 12, 28, 15, 59), -90.0),  # 9:59 by the sun
    (datetime(2026, 12, 28, 19, 10), -60.0),  # 15:10
    (datetime(2026, 12, 27, 19, 0), -90.0),  # yesterday
    (datetime(2026, 12, 28, 19, 31), -90.0),  # in the future: a camera with a wrong clock
])
def test_no_photo_from_another_time_of_day_or_another_day(time, lon):
    assert daily.photo_of_the_day(named(time), lon, NOW) is None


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
