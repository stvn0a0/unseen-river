"""The daily check: each camera's photo of the day, and the gauge reading next to it.

It needs nothing outside Python's standard library, so it can run anywhere.
All times are UTC without a zone.
"""

import math
from datetime import date, datetime, timedelta

from unseen_river import usgs

MIDDAY_HOURS = range(10, 15)  # by the sun at the camera, as in training
SETTLED = timedelta(hours=17)  # by the sun: midday ends at 15, and readings arrive up to an hour and a half late
LOOK_BACK = timedelta(hours=32)  # from any moment, this reaches the start of the last finished midday
NEAREST = timedelta(minutes=30)  # between a photo and its reading, at most
AT_ONCE = 60  # gauges asked for in one request


def taken_at(name: str) -> datetime | None:
    """When a photo was taken, going by its name."""
    try:
        return datetime.strptime(name.rpartition("___")[2], "%Y-%m-%dT%H-%M-%SZ.jpg")
    except ValueError:
        return None


def finished_day(lon: float, now: datetime) -> date:
    """The last day whose midday is over at the camera, by the sun, with its readings in.

    It stays the same for 24 hours, so a run that starts hours late looks at the same day.
    """
    return (now + timedelta(hours=lon / 15) - SETTLED).date()


def photo_of_the_day(names: list[str], lon: float, now: datetime) -> tuple[datetime, str] | None:
    """The newest midday photo of the last finished day, by the sun at the camera."""
    sun, day = timedelta(hours=lon / 15), finished_day(lon, now)
    fits = [(time, name) for name in names if (time := taken_at(name))
            and (time + sun).date() == day and (time + sun).hour in MIDDAY_HOURS]
    return max(fits, default=None)


def level_at(time: datetime, readings: list[tuple[datetime, float]]) -> float | None:
    """The reading nearest to a moment, if one is near enough. Of two equally near, the earlier one."""
    near = [(abs(at - time), at, level) for at, level in readings if abs(at - time) <= NEAREST]
    return min(near)[2] if near else None


def readings_of(client: usgs.Client, series: dict[str, str], start: datetime, end: datetime,
                at_once: int = AT_ONCE) -> dict[str, list[tuple[datetime, float]]]:
    """The water levels of many gauges, oldest first. series has the id of each site's time series."""
    sites, found = list(series), {site: [] for site in series}
    for first in range(0, len(sites), at_once):
        for feature in client._features(
                "continuous", skipGeometry="true", limit=usgs.PAGE_SIZE, parameter_code=usgs.GAUGE_HEIGHT,
                properties="time,value,time_series_id,monitoring_location_id",
                monitoring_location_id=",".join(f"USGS-{site}" for site in sites[first:first + at_once]),
                time=f"{usgs._stamp(start)}/{usgs._stamp(end)}"):
            item = feature["properties"]
            site = item["monitoring_location_id"].removeprefix("USGS-")
            if item["time_series_id"] != series.get(site) or item["value"] is None:
                continue
            level = float(item["value"])
            if math.isfinite(level) and level > usgs.MISSING_BELOW:
                found[site].append((usgs._utc(item["time"]), level))
    return {site: sorted(levels) for site, levels in found.items()}
