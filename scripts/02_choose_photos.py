"""Step 2: choose each camera's photos and join them to gauge readings.

Takes every site whose readings step 1 has saved and writes
data/samples/<cam_id>.json (samples, and extremes for use in training only), or
lists the camera in data/unusable.json with the reason. Cameras already done are
left alone, so run it again as more readings arrive. A camera whose photo list
couldn't be fetched is tried again on the next run.
"""

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from unseen_river.sampling import choose, extremes, join, midday, usable
from unseen_river.usgs import NETWORK_ERRORS, BadReply, Client, select_candidates

ROOT = Path(__file__).resolve().parents[1]
# A day or two wider than the local dates we keep, which midday() then applies.
ASK_FROM, ASK_TO = datetime(2025, 6, 14), datetime(2026, 12, 17)


def read_json(path: Path, default):
    # Read in one go: step 1 can't replace a file that is open here.
    return json.loads(path.read_bytes()) if path.exists() else default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(part, path)


def joined_samples(client, record: dict, readings: Path) -> list:
    with np.load(readings) as gauge:
        times, levels = gauge["time"], gauge["level"]
    names = client.photo_names(record["cam_id"], ASK_FROM, ASK_TO)
    return join(midday(names, record["lon"]), times, levels)


def as_json(samples: list) -> list[dict]:
    return [dict(time=s.time.isoformat(), name=s.name, level=s.level) for s in samples]


def run(client, data: Path, pilot: dict[str, str], limit: int | None = None) -> int:
    """Handle the sites that are ready and not yet done. Returns how many failed."""
    cameras = read_json(data / "cameras.json", None)
    if cameras is None:
        sys.exit("data/cameras.json is missing: run scripts/01_gauges.py first")
    records = read_json(data / "sites.json", [])
    skipped = read_json(data / "skipped.json", {})
    unusable = read_json(data / "unusable.json", {})

    ready = {r["site"]: r for r in records if (data / "gauges" / f"{r['site']}.npz").exists()}
    pending = sorted(
        (r for r in ready.values()
         if r["cam_id"] not in unusable and not (data / "samples" / f"{r['cam_id']}.json").exists()),
        key=lambda r: r["cam_id"])[:limit]

    failed = 0
    for number, record in enumerate(pending, 1):
        cam_id = record["cam_id"]
        try:
            samples = joined_samples(client, record, data / "gauges" / f"{record['site']}.npz")
        except (*NETWORK_ERRORS, BadReply) as error:
            # Not a fact about the camera, so it is tried again on the next run.
            failed += 1
            outcome = f"failed, left for the next run: {error!r}"
        else:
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
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {number}/{len(pending)} {cam_id} {outcome}", flush=True)

    waiting = sum(1 for cam in select_candidates(cameras, pilot)
                  if cam["nwisId"] not in ready and cam["nwisId"] not in skipped)
    print(f"Done: {client.requests} requests made, {failed} cameras failed.")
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
