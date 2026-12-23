"""Step 3: split the usable cameras into training, practice and final-test groups.

Writes rules/split.json. Run it once steps 1 and 2 have finished, and before the
rules are locked. It asks the gauge service only for the basin of a pilot site
that step 1 saved no record for.
"""

import sys
from pathlib import Path

from unseen_river.split import level_change, make_split
from unseen_river.store import GROUPS, read_json, write_json
from unseen_river.usgs import Client, select_candidates

ROOT = Path(__file__).resolve().parents[1]
FINAL_MIN, TRAIN_MIN = 80, 180


def check_finished(data: Path, cameras: list[dict], records: list[dict], pilot: dict[str, str]) -> None:
    """Stop unless every candidate has been through steps 1 and 2."""
    handled = {r["site"] for r in records} | set(read_json(data / "skipped.json", {}))
    refused = set(read_json(data / "failed.json", {})) - handled
    waiting = [c for c in select_candidates(cameras, pilot) if c["nwisId"] not in handled | refused]
    if waiting:
        sys.exit(f"{len(waiting)} sites have no gauge data yet: run scripts/01_gauges.py again.")
    unusable = read_json(data / "unusable.json", {})
    pending = [r for r in records
               if r["cam_id"] not in unusable and not (data / "samples" / f"{r['cam_id']}.json").exists()]
    if pending:
        sys.exit(f"{len(pending)} cameras have no photos chosen yet: run scripts/02_choose_photos.py again.")
    if refused:
        print(f"{len(refused)} sites the service refused to answer for are left out")


def camera(data: Path, record: dict) -> dict:
    """What make_split needs to know. level_change is None for an unusable camera."""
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


def run(client, data: Path, rules: Path) -> None:
    if (rules / "LOCK.txt").exists():
        sys.exit(f"{rules / 'LOCK.txt'} exists: the split is locked and stays as it is.")
    pilot = read_json(rules / "pilot_sites.json", None)
    if pilot is None:
        sys.exit("rules/pilot_sites.json is missing")
    cameras = read_json(data / "cameras.json", None)
    records = read_json(data / "sites.json", None)
    if cameras is None or records is None:
        sys.exit("data/ has no gauge records: run scripts/01_gauges.py first")
    check_finished(data, cameras, records, pilot)

    cams = [camera(data, record) for record in records]
    cams += unrecorded(client, sorted(set(pilot) - {r["site"] for r in records}), cameras)
    split = make_split(cams, set(pilot))

    by_id = {c["cam_id"]: c for c in cams}
    for group in GROUPS:
        basins = {by_id[i]["huc4"] for i in split[group]}
        print(f"{group}: {len(split[group])} cameras in {len(basins)} basins")
    for group, least in (("final", FINAL_MIN), ("train", TRAIN_MIN)):
        if len(split[group]) < least:
            sys.exit(f"Stopped: {group} has {len(split[group])} cameras, fewer than {least}. "
                     "Nothing written. Reconsider before changing any rule.")

    split["cameras"] = {
        i: {key: by_id[i][key] for key in ("site", "huc4", "state", "level_change")}
        for group in GROUPS for i in split[group]
    }
    write_json(rules / "split.json", split)
    print(f"Wrote {rules / 'split.json'}")


def main() -> None:
    run(Client(), ROOT / "data", ROOT / "rules")


if __name__ == "__main__":
    main()
