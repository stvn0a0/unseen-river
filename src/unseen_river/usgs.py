"""All requests to USGS, pacing and parsing.

Requests go out one at a time through a Client. When the service says to slow
down, the Client waits as long as it asks, and it sits out network and server
trouble for an hour before giving up. All times are UTC without a zone.
"""

import gzip
import http.client
import json
import math
import random
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode

GAUGE_API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"
PHOTO_API = "https://api.waterdata.usgs.gov/nims/v0"
USER_AGENT = "unseen-river-research/1.0"

GAUGE_HEIGHT = "00065"
PAGE_SIZE = 50_000
WINDOW = timedelta(days=275)
LOCATION_BATCH = 200
NEARBY_DEGREES = (0.15, 0.5, 1.5)
# The service writes a missing reading as -999999. No real gauge height is this low.
MISSING_BELOW = -900.0
CREATED_BEFORE = "2025-12-15"
PHOTO_SINCE = "2026-12-01"
ORDER_SEED = 2026
FIRST_RETRY_WAIT = 3
LONGEST_RETRY_WAIT = 300
GIVE_UP_WAITED = 3600
NETWORK_ERRORS = (OSError, http.client.HTTPException)
# What gzip raises for a damaged reply. BadGzipFile is also an OSError.
DAMAGED = (gzip.BadGzipFile, zlib.error, EOFError)


class RateLimited(Exception):
    """The service asked for a longer wait than the Client is allowed to sit out."""


class BadReply(Exception):
    """The service answered with something that can't be read."""


def http_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=90) as reply:
        body = reply.read()
        return gzip.decompress(body) if reply.headers.get("Content-Encoding") == "gzip" else body


def _utc(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(timezone.utc).replace(tzinfo=None)


def _refusal_wait(retry_after: str | None) -> int:
    """Seconds asked for by Retry-After, which is a number or a date (600 if neither)."""
    if retry_after is None:
        return 600
    if retry_after.strip().isdigit():
        return int(retry_after)
    try:
        when = parsedate_to_datetime(retry_after)
    except ValueError:
        return 600
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0, math.ceil((when - datetime.now(timezone.utc)).total_seconds()))


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def pick_series(series: list[dict], start: datetime, still_active: datetime) -> dict | None:
    """The primary point series that covers the period we need.

    It began by `start` and reported on or after `still_active`.
    Returns None if there is none. Of several, the one that reported last wins.
    """
    current = [
        s for s in series
        if s["kind"] == "Points" and s["primary"] and s["begin"] and s["end"]
        and _utc(s["begin"]) <= start and _utc(s["end"]) >= still_active
    ]
    return max(current, key=lambda s: (_utc(s["end"]), s["id"]), default=None)


def select_candidates(cameras: list[dict], pilot: dict[str, str]) -> list[dict]:
    """One camera per gauge site, in a fixed random order.

    Only visible cameras created before CREATED_BEFORE, with a photo on or after
    PHOTO_SINCE, count. A site gets its pilot camera (`pilot` maps site to camera
    id) if that one counts, and otherwise its oldest that does. The random order keeps an interrupted run a fair sample.
    """
    by_site: dict[str, list[dict]] = {}
    for cam in cameras:
        if (cam.get("nwisId") and not cam.get("hideCam") and cam["createdDate"] < CREATED_BEFORE
                and (cam.get("newestImageDT") or "") >= PHOTO_SINCE):
            by_site.setdefault(cam["nwisId"], []).append(cam)
    chosen = [
        min(by_site[site], key=lambda c: (c["camId"] != pilot.get(site), c["createdDate"], c["camId"]))
        for site in sorted(by_site)
    ]
    random.Random(ORDER_SEED).shuffle(chosen)
    return chosen


class Client:
    def __init__(self, get=http_get, sleep=time.sleep, max_wait: float | None = None,
                 photo_limit: int = PAGE_SIZE):
        """max_wait is the longest refusal, in seconds, to sit out; None means any."""
        self._get = get
        self._sleep = sleep
        self._max_wait = max_wait
        self._photo_limit = photo_limit
        self.requests = 0

    def download(self, url: str) -> bytes:
        """Fetch one URL, waiting out refusals and network and server trouble."""
        wait, waited = FIRST_RETRY_WAIT, 0
        while True:
            self.requests += 1
            try:
                return self._get(url)
            except urllib.error.HTTPError as error:
                if error.code == 429:
                    self._refused(_refusal_wait(error.headers.get("Retry-After")) + 15)
                    continue
                if error.code < 500 and error.code != 408:
                    raise
                trouble = error
            except DAMAGED as error:
                raise BadReply(f"damaged reply: {error!r}") from error
            except NETWORK_ERRORS as error:
                trouble = error
            if waited >= GIVE_UP_WAITED:
                raise trouble
            print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {trouble!r}, trying again in {wait} s", flush=True)
            self._sleep(wait)
            waited += wait
            wait = min(wait * 2, LONGEST_RETRY_WAIT)

    def _refused(self, seconds: int) -> None:
        now = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        if self._max_wait is not None and seconds > self._max_wait:
            raise RateLimited(f"{now} refused with a {seconds} s wait")
        print(f"{now} refused, waiting {seconds} s", flush=True)
        self._sleep(seconds)

    def _json(self, url: str):
        try:
            return json.loads(self.download(url))
        except ValueError as error:
            raise BadReply(f"not JSON: {error}") from error

    def _features(self, collection: str, **query) -> list[dict]:
        """Every item of a gauge service query, following its next pages."""
        url = f"{GAUGE_API}/{collection}/items?{urlencode(dict(f='json', **query))}"
        features = []
        while url:
            page = self._json(url)
            try:
                features += page["features"]
                url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
            except (KeyError, TypeError) as error:
                raise BadReply(f"no features or links: {error!r}") from error
        return features

    def cameras(self) -> list[dict]:
        cameras = self._json(f"{PHOTO_API}/cameras")
        if not (isinstance(cameras, list) and cameras
                and all(isinstance(c, dict) and "camId" in c for c in cameras)):
            raise BadReply("not a camera list")
        return cameras

    def locations(self, sites: list[str]) -> dict[str, dict]:
        """Site type and basin code (which may be None) of each site the service knows."""
        found = {}
        for first in range(0, len(sites), LOCATION_BATCH):
            ids = ",".join(f"USGS-{site}" for site in sites[first:first + LOCATION_BATCH])
            for feature in self._features("monitoring-locations", id=ids, skipGeometry="true", limit=LOCATION_BATCH):
                p = feature["properties"]
                found[p["monitoring_location_number"]] = dict(
                    site_type=p["site_type_code"], huc=p["hydrologic_unit_code"])
        return found

    def nearest_basin(self, lat: float, lon: float) -> tuple[str, str] | None:
        """(site, basin code) of the nearest stream gauge that has one, or None.

        Looks in a small box first and widens it only if that has none.
        """
        def distance(feature):
            x, y = feature["geometry"]["coordinates"][:2]
            return math.hypot((x - lon) * math.cos(math.radians(lat)), y - lat)

        for d in NEARBY_DEGREES:
            features = self._features(
                "monitoring-locations", site_type_code="ST", limit=PAGE_SIZE,
                bbox=f"{lon - d:.5f},{lat - d:.5f},{lon + d:.5f},{lat + d:.5f}")
            with_basin = [f for f in features if f["properties"]["hydrologic_unit_code"] and f["geometry"]]
            if with_basin:
                p = min(with_basin, key=distance)["properties"]
                return p["monitoring_location_number"], p["hydrologic_unit_code"]
        return None

    def level_series(self, site: str) -> list[dict]:
        """The site's water-level series, as dicts that pick_series reads."""
        features = self._features(
            "time-series-metadata", skipGeometry="true",
            monitoring_location_id=f"USGS-{site}", parameter_code=GAUGE_HEIGHT)
        return [
            dict(id=p["id"], begin=p.get("begin_utc"), end=p.get("end_utc"),
                 kind=p.get("computation_period_identifier"), primary=p.get("primary") == "Primary",
                 huc=p.get("hydrologic_unit_code"))
            for p in (f["properties"] for f in features)
        ]

    def readings(self, site: str, series_id: str, start: datetime, end: datetime) -> list[tuple[datetime, float]]:
        """One series' water levels from start to end, oldest first, without missing values."""
        levels = {}
        while start < end:
            stop = min(start + WINDOW, end)
            features = self._features(
                "continuous", skipGeometry="true", limit=PAGE_SIZE,
                properties="time,value,time_series_id",
                monitoring_location_id=f"USGS-{site}", parameter_code=GAUGE_HEIGHT,
                time=f"{_stamp(start)}/{_stamp(stop)}")
            for p in (f["properties"] for f in features):
                if p["time_series_id"] != series_id or p["value"] is None:
                    continue
                level = float(p["value"])
                if math.isfinite(level) and level > MISSING_BELOW:
                    levels[_utc(p["time"])] = level
            start = stop
        return sorted(levels.items())

    def photo_names(self, cam_id: str, start: datetime, end: datetime) -> list[str]:
        """File names of the camera's photos from start to end."""
        query = dict(camId=cam_id, after=_stamp(start), before=_stamp(end), limit=self._photo_limit)
        names = self._json(f"{PHOTO_API}/listFiles?{urlencode(query)}")
        if not (isinstance(names, list) and all(isinstance(name, str) for name in names)):
            raise BadReply("not a list of photo names")
        if len(names) >= self._photo_limit and end - start > timedelta(days=1):
            # A full reply may be cut off, so ask again for each half.
            middle = start + (end - start) / 2
            names = self.photo_names(cam_id, start, middle) + self.photo_names(cam_id, middle, end)
        return sorted(set(names))
