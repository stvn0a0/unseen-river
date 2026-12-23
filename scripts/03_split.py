"""Step 3: split the usable cameras into training, practice and final-test groups.

Writes rules/split.json. Run it once steps 1 and 2 have finished, and before the
rules are locked. It asks the gauge service only for the basin of a pilot site
that step 1 saved no record for.

A camera whose photo list step 2 can't get, however often it is run, can be
named with --leave-out. It goes in no group and is listed in split.json.
"""

import argparse
import sys
from pathlib import Path

from unseen_river.split import level_change, make_split
from unseen_river.store import GROUPS, read_json, write_json
from unseen_river.usgs import Client, select_candidates

ROOT = Path(__file__).resolve().parents[1]
FINAL_MIN, TRAIN_MIN = 80, 180


def check_left_out(data: Path, records: list[dict], leave_out: list[str]) -> None:
    """Stop unless each camera has gauge data and is still waiting for its photos."""
    unusable = read_json(data / "unusable.json", {})
    by_cam = {r["cam_id"]: r for r in records}
    for cam_id in leave_out:
        record = by_cam.get(cam_id)
        if record is None or not (data / "gauges" / f"{record['site']}.npz").exists():
            problem = "has no gauge data"
        elif cam_id in unusable:
            problem = "is already listed as unusable"
        elif (data / "samples" / f"{cam_id}.json").exists():
            problem = "already has its photos chosen"
        else:
            continue
        sys.exit(f"Can't leave out {cam_id}: it {problem}.")


def check_finished(data: Path, cameras: list[dict], records: list[dict], pilot: dict[str, str],
                   leave_out: list[str]) -> None:
    """Stop unless every candidate not left out has been through steps 1 and 2."""
    handled = {r["site"] for r in records} | set(read_json(data / "skipped.json", {}))
    refused = set(read_json(data / "failed.json", {})) - handled
    waiting = [c for c in select_candidates(cameras, pilot) if c["nwisId"] not in handled | refused]
    if waiting:
        sys.exit(f"{len(waiting)} sites have no gauge data yet: run scripts/01_gauges.py again.")
    unusable = read_json(data / "unusable.json", {})
    pending = [r for r in records
               if r["cam_id"] not in unusable and r["cam_id"] not in leave_out
               and not (data / "samples" / f"{r['cam_id']}.json").exists()]
    if pending:
        sys.exit(f"{len(pending)} cameras have no photos chosen yet: run scripts/02_choose_photos.py again.")
    if refused:
        print(f"{len(refused)} sites the service refused to answer for are left out")


def camera(data: Path, record: dict) -> dict:
    """What make_split needs to know. level_change is None for a camera with no samples."""
    saved = read_json(data / "samples" / f"{record['cam_id']}.json", None)
    return dict(
        cam_id=record["cam_id"], site=record["site"], huc4=record["huc"][:4], state=record["state"],
        level_change=None if saved is None else level_change([s["level"] for s in saved["samples"]]))


def unrecorded(client, sites: list[str], cameras: list[dict]) -> list[dict]:
    """The basin of each pilot site that has no record, as an unusable camera."""
    if not sites:
        return []
    locations = client.locations(sites)
    found = []
    for site in sites:
        huc = locations.get(site, {}).get("huc")
        if not huc:
            cam = next((c for c in cameras if c.get("nwisId") == site), None)
            neighbor = cam and client.nearest_basin(float(cam["lat"]), float(cam["lng"]))
            if not neighbor:
                sys.exit(f"No basin code for pilot site {site}, so its basin can't be kept out of the final test.")
            huc = neighbor[1]
        found.append(dict(cam_id=None, site=site, huc4=huc[:4], level_change=None))
    return found


def run(client, data: Path, rules: Path, leave_out: list[str] = ()) -> None:
    if (rules / "LOCK.txt").exists():
        sys.exit(f"{rules / 'LOCK.txt'} exists: the split is locked and stays as it is.")
    pilot = read_json(rules / "pilot_sites.json", None)
    if pilot is None:
        sys.exit("rules/pilot_sites.json is missing")
    cameras = read_json(data / "cameras.json", None)
    records = read_json(data / "sites.json", None)
    if cameras is None or records is None:
        sys.exit("data/ has no gauge records: run scripts/01_gauges.py first")
    leave_out = sorted(set(leave_out))
    check_left_out(data, records, leave_out)
    check_finished(data, cameras, records, pilot, leave_out)

    cams = [camera(data, record) for record in records]
    cams += unrecorded(client, sorted(set(pilot) - {r["site"] for r in records}), cameras)
    split = make_split(cams, set(pilot))

    by_id = {c["cam_id"]: c for c in cams}
    for group in GROUPS:
        basins = {by_id[i]["huc4"] for i in split[group]}
        print(f"{group}: {len(split[group])} cameras in {len(basins)} basins")
    if leave_out:
        print(f"left out: {', '.join(leave_out)}")
    for group, least in (("final", FINAL_MIN), ("train", TRAIN_MIN)):
        if len(split[group]) < least:
            sys.exit(f"Stopped: {group} has {len(split[group])} cameras, fewer than {least}. "
                     "Nothing written. Reconsider before changing any rule.")

    split["cameras"] = {
        i: {key: by_id[i][key] for key in ("site", "huc4", "state", "level_change")}
        for group in GROUPS for i in split[group]
    }
    split["left_out"] = leave_out
    write_json(rules / "split.json", split)
    print(f"Wrote {rules / 'split.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split the cameras into groups.")
    parser.add_argument("--leave-out", action="append", default=[], metavar="CAM_ID",
                        help="leave out a camera whose photo list keeps failing (may be repeated)")
    args = parser.parse_args()
    run(Client(), ROOT / "data", ROOT / "rules", args.leave_out)


if __name__ == "__main__":
    main()
