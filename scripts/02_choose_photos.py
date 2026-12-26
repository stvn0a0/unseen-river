"""Step 2: choose each camera's photos and join them to gauge readings.

Takes every site whose readings step 1 has saved and writes
data/samples/<cam_id>.json (samples, and extremes for use in training only), or
lists the camera in data/unusable.json with the reason. Cameras already done are
left alone, so run it again as more readings arrive. A camera whose photo list
couldn't be fetched is tried again on the next run. If the service refused it
for good (a 4xx other than 408 or 429), it is also noted in
data/photo_failed.json, and doesn't count toward the failures that stop a run.
A 401 or 403 is the exception, as it may mean we are being blocked: it counts
toward those failures, and is noted only if a later camera in the run succeeds,
or, if the run ends without stopping, a camera already saved still answers then.
"""

import argparse
import sys
import urllib.error
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from unseen_river.sampling import choose, extremes, join, midday, taken_at, usable
from unseen_river.store import read_json, write_json
from unseen_river.usgs import NETWORK_ERRORS, BadReply, Client, select_candidates

ROOT = Path(__file__).resolve().parents[1]
# A day or two wider than the local dates we keep, which midday() then applies.
ASK_FROM, ASK_TO = datetime(2025, 6, 14), datetime(2026, 12, 17)
GIVE_UP_AFTER = 5


def joined_samples(client, record: dict, readings: Path) -> tuple[list, int]:
    """The camera's joined samples, and how many photo names couldn't be read."""
    with np.load(readings) as gauge:
        times, levels = gauge["time"], gauge["level"]
    names = client.photo_names(record["cam_id"], ASK_FROM, ASK_TO)
    bad = sum(taken_at(name) is None for name in names)
    return join(midday(names, record["lon"]), times, levels), bad


def as_json(samples: list) -> list[dict]:
    return [dict(time=s.time.isoformat(), name=s.name, level=s.level) for s in samples]


def refused_for_good(error: Exception) -> bool:
    """True for a 4xx that says something about this camera, not about the service."""
    return isinstance(error, urllib.error.HTTPError) and 400 <= error.code < 500 and error.code not in (408, 429)


def still_works(client, data: Path) -> bool:
    """True if a saved camera's photos can be listed right now, so we aren't blocked."""
    saved = min((data / "samples").glob("*.json"), default=None)
    if saved is None:
        return False
    try:
        return bool(client.photo_names(saved.stem, ASK_FROM, ASK_TO))
    except (*NETWORK_ERRORS, BadReply):
        return False


def run(client, data: Path, pilot: dict[str, str], limit: int | None = None) -> int:
    """Handle the sites that are ready and not yet done. Returns how many failed."""
    cameras = read_json(data / "cameras.json", None)
    if cameras is None:
        sys.exit("data/cameras.json is missing: run scripts/01_gauges.py first")
    records = read_json(data / "sites.json", [])
    skipped = read_json(data / "skipped.json", {})
    unusable = read_json(data / "unusable.json", {})
    refused = read_json(data / "photo_failed.json", {})

    ready = {r["site"]: r for r in records if (data / "gauges" / f"{r['site']}.npz").exists()}
    pending = sorted(
        (r for r in ready.values()
         if r["cam_id"] not in unusable and not (data / "samples" / f"{r['cam_id']}.json").exists()),
        key=lambda r: r["cam_id"])[:limit]

    failed = in_a_row = bad_names = 0
    held = {}  # refused with a 401 or 403, noted once a later camera succeeds
    for number, record in enumerate(pending, 1):
        cam_id = record["cam_id"]
        try:
            samples, bad = joined_samples(client, record, data / "gauges" / f"{record['site']}.npz")
        except (*NETWORK_ERRORS, BadReply) as error:
            # Not a fact about the camera, so it is tried again on the next run.
            failed += 1
            if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403):
                held[cam_id] = str(error)
                in_a_row += 1
            elif refused_for_good(error):
                refused[cam_id] = str(error)
                write_json(data / "photo_failed.json", refused)
            else:
                in_a_row += 1
            outcome = f"failed, left for the next run: {error!r}"
        else:
            in_a_row = 0
            if refused.pop(cam_id, None) or held:
                refused |= held
                held = {}
                write_json(data / "photo_failed.json", refused)
            reason = usable(samples)
            if reason:
                unusable[cam_id] = reason
                write_json(data / "unusable.json", unusable)
                outcome = f"unusable: {reason} ({len(samples)} joined)"
            else:
                chosen = choose(samples, cam_id)
                extra = extremes(samples, chosen)
                write_json(data / "samples" / f"{cam_id}.json", dict(
                    cam_id=cam_id, site=record["site"], samples=as_json(chosen), extremes=as_json(extra)))
                outcome = f"saved {len(chosen)} samples and {len(extra)} extremes of {len(samples)} joined"
            if bad:
                bad_names += bad
                outcome += f" ({bad} bad names ignored)"
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {number}/{len(pending)} {cam_id} {outcome}", flush=True)
        if in_a_row == GIVE_UP_AFTER:
            print(f"Stopping after {GIVE_UP_AFTER} failures in a row.", flush=True)
            break
    else:
        if held and still_works(client, data):
            write_json(data / "photo_failed.json", refused | held)
        elif held:
            print(f"{len(held)} refused cameras not noted in photo_failed.json: no saved camera "
                  "answered, so we may be blocked.")

    waiting = sum(1 for cam in select_candidates(cameras, pilot)
                  if cam["nwisId"] not in ready and cam["nwisId"] not in skipped)
    print(f"Done: {client.requests} requests made, {failed} cameras failed.")
    if bad_names:
        print(f"bad photo names ignored: {bad_names}")
    print(f"usable: {len(list((data / 'samples').glob('*.json')))}")
    for reason, count in sorted(Counter(unusable.values()).items()):
        print(f"unusable, {reason}: {count}")
    print(f"waiting for gauge data: {waiting}")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose photos and join them to readings.")
    parser.add_argument("--limit", type=int, help="handle at most LIMIT cameras")
    args = parser.parse_args()

    pilot = read_json(ROOT / "rules" / "pilot_sites.json", None)
    if pilot is None:
        sys.exit("rules/pilot_sites.json is missing")
    sys.exit(1 if run(Client(), ROOT / "data", pilot, args.limit) else 0)


if __name__ == "__main__":
    main()
