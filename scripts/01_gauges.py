"""Step 1: collect the gauge record of every candidate camera.

Saves data/gauges/<site>.npz (time, level) and data/sites.json, and lists the
sites it leaves out, with the reason, in data/skipped.json. It can be stopped at
any moment: run it again and it goes on where it was.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from unseen_river.usgs import NETWORK_ERRORS, Client, RateLimited, pick_series, select_candidates

ROOT = Path(__file__).resolve().parents[1]
START, END = datetime(2025, 6, 15), datetime(2026, 12, 15)
BEGUN_BY = datetime(2025, 12, 15)
STILL_ACTIVE = datetime(2026, 12, 1)
TIDAL_TYPES = {"ST-TS", "ES"}
GIVE_UP_AFTER = 5


class Skip(Exception):
    """The service answered, and the site can't be used."""


def write_atomically(path: Path, write) -> None:
    """Fill a temporary file with write(file), then rename it over path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as file:
        write(file)
    os.replace(part, path)


def write_json(path: Path, value) -> None:
    write_atomically(path, lambda file: file.write(json.dumps(value, indent=1).encode()))


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def collect(client, cam: dict, location: dict | None, gauges: Path) -> tuple[dict, int]:
    """Save one site's readings. Returns its record and the number of readings."""
    site = cam["nwisId"]
    series = pick_series(client.level_series(site), BEGUN_BY, STILL_ACTIVE)
    if series is None:
        raise Skip("no current water-level series")
    if location is None:
        raise Skip("no monitoring location")

    lat, lon = float(cam["lat"]), float(cam["lng"])
    huc, huc_from = series["huc"] or location["huc"], None
    if not huc:
        neighbor = client.nearest_basin(lat, lon)
        if neighbor is None:
            raise Skip("no basin code")
        huc_from, huc = neighbor

    readings = client.readings(site, series["id"], START, END)
    if not readings:
        raise Skip("no readings")
    times, levels = zip(*readings)
    write_atomically(gauges / f"{site}.npz", lambda file: np.savez(
        file, time=np.array(times, dtype="datetime64[s]"), level=np.array(levels)))

    record = dict(site=site, cam_id=cam["camId"], huc=huc, huc_from=huc_from, lat=lat, lon=lon,
                  state=cam["stateAbrv"], tidal=location["site_type"] in TIDAL_TYPES)
    return record, len(readings)


def run(client, data: Path, pilot: dict[str, str], limit: int | None = None) -> int:
    """Collect every candidate not yet saved or skipped. Returns how many failed."""
    cameras = read_json(data / "cameras.json", None)
    if cameras is None:
        cameras = client.cameras()
        write_json(data / "cameras.json", cameras)
    candidates = select_candidates(cameras, pilot)

    records = read_json(data / "sites.json", [])
    skipped = read_json(data / "skipped.json", {})
    done = set(skipped) | {r["site"] for r in records if (data / "gauges" / f"{r['site']}.npz").exists()}
    pending = [(number, cam) for number, cam in enumerate(candidates[:limit], 1) if cam["nwisId"] not in done]
    print(f"{len(candidates)} candidates, {len(pending)} to collect", flush=True)
    if not pending:
        return 0

    locations = client.locations([cam["nwisId"] for _, cam in pending])
    failed = in_a_row = 0
    for number, cam in pending:
        site = cam["nwisId"]
        try:
            record, count = collect(client, cam, locations.get(site), data / "gauges")
        except Skip as skip:
            skipped[site] = dict(cam_id=cam["camId"], reason=str(skip))
            write_json(data / "skipped.json", skipped)
            outcome, in_a_row = f"skipped: {skip}", 0
        except (*NETWORK_ERRORS, json.JSONDecodeError) as error:
            # Not a fact about the site, so it is tried again on the next run.
            failed, in_a_row = failed + 1, in_a_row + 1
            outcome = f"failed, left for the next run: {error!r}"
        else:
            records = [r for r in records if r["site"] != site] + [record]
            write_json(data / "sites.json", records)
            outcome, in_a_row = f"saved {count} readings", 0
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {number}/{len(candidates)} {site} {outcome}"
              f" ({client.requests} requests so far)", flush=True)
        if in_a_row == GIVE_UP_AFTER:
            print(f"Stopping after {GIVE_UP_AFTER} failures in a row.", flush=True)
            break
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect gauge records.")
    parser.add_argument("--limit", type=int, help="only the first LIMIT candidates")
    parser.add_argument("--max-wait", type=float, metavar="SECONDS",
                        help="stop instead of waiting when the service asks for longer than this")
    args = parser.parse_args()

    client = Client(max_wait=args.max_wait)
    pilot = read_json(ROOT / "rules" / "pilot_sites.json", None)
    if pilot is None:
        sys.exit("rules/pilot_sites.json is missing")
    try:
        failed = run(client, ROOT / "data", pilot, args.limit)
    except RateLimited as refusal:
        print(f"Stopped: {refusal}. Run again later. {client.requests} requests made.")
        sys.exit(2)
    print(f"Done: {client.requests} requests made, {failed} sites failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
