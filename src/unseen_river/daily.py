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


def photo_on(day: date, names: list[str], lon: float) -> tuple[datetime, str] | None:
    """The newest midday photo of a day, by the sun at the camera."""
    sun = timedelta(hours=lon / 15)
    fits = [(time, name) for name in names if (time := taken_at(name))
            and (time + sun).date() == day and (time + sun).hour in MIDDAY_HOURS]
    return max(fits, default=None)


def photo_of_the_day(names: list[str], lon: float, now: datetime) -> tuple[datetime, str] | None:
    """The newest midday photo of the last finished day."""
    return photo_on(finished_day(lon, now), names, lon)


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


# The live record. A day is dict(day, background, shots, missing): shots has, for each
# camera, dict(time, name, level, score, season), and missing the reason for each camera
# without one. The days before the record began are background: compared with, never counted.

WITHIN = 30  # days between the two photos of a pair, at most
CATCH_UP = 7  # days a run makes up for, at most


def days_to_do(last: date, newest: date) -> list[date]:
    """The finished days after the last recorded one, oldest first, and at most CATCH_UP of them."""
    missed = (newest - last).days
    return [newest - timedelta(days=back) for back in range(min(missed, CATCH_UP) - 1, -1, -1)]


def _right(new: float, old: float, higher: bool) -> float:
    """1 if the scores put the pair in the gauge's order, 0 if not. Equal scores are half right."""
    return 0.5 if new == old else float((new > old) == higher)


def compare(new: dict, earlier: list[dict]) -> dict:
    """How many pairs a new photo makes with earlier ones, and how many of them each method gets right."""
    pairs = [(new["level"] > old["level"], old) for old in earlier if new["level"] != old["level"]]
    return dict(pairs=len(pairs), **{
        method: sum(_right(new[key], old[key], higher) for higher, old in pairs)
        for method, key in (("model", "score"), ("season", "season"))})


def _averages(counts: dict[str, dict]) -> dict:
    """The share right of each method, as the average over cameras, so that each camera counts the same."""
    counts = [count for count in counts.values() if count["pairs"]]
    return dict(cameras=len(counts), pairs=sum(count["pairs"] for count in counts), **{
        method: round(sum(count[method] / count["pairs"] for count in counts) / len(counts), 4) if counts else None
        for method in ("model", "season")})


def summary(days: list[dict]) -> dict | None:
    """The state of the record after its last day, worked out from all days. None if it hasn't begun."""
    days = sorted(days, key=lambda record: record["day"])
    counted = [record for record in days if not record["background"]]
    if not counted:
        return None
    total, today = {}, {}
    for record in counted:
        now, today = date.fromisoformat(record["day"]), {}
        before = [old for old in days if 1 <= (now - date.fromisoformat(old["day"])).days <= WITHIN]
        for cam_id, shot in record["shots"].items():
            today[cam_id] = compare(shot, [old["shots"][cam_id] for old in before if cam_id in old["shots"]])
            so_far = total.setdefault(cam_id, dict(pairs=0, model=0.0, season=0.0))
            for key in so_far:
                so_far[key] += today[cam_id][key]
    # from the last background day on, every day should be there
    since = [date.fromisoformat(record["day"]) for record in [old for old in days if old["background"]][-1:] + counted]
    missing = {}
    for reason in counted[-1]["missing"].values():
        missing[reason] = missing.get(reason, 0) + 1
    return dict(began=counted[0]["day"], day=counted[-1]["day"], days=len(counted),
                lost=(since[-1] - since[0]).days + 1 - len(since), **_averages(total), today=_averages(today), missing=dict(sorted(missing.items())))
