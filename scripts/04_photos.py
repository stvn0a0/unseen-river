"""Step 4: download the photos, then cover the writing on them.

    python scripts/04_photos.py download
    python scripts/04_photos.py cover

"download" fetches the 720-pixel photos of all three groups and only checks that
each is whole and not blank. A photo that is broken, blank or not on the server
goes in data/bad_photos.json and is left out from then on. Any other failure is
tried again on the next run.

A 401 or 403 may mean we are being blocked, not that one photo is missing. After
GIVE_UP_AFTER of them in a row the run stops and records none of them; one that
gets through, or a 404, starts the count again.

"cover" saves a copy of every training and practice photo with its writing
painted over. Final-test photos are covered only by the final-test script.

Both leave finished photos alone, so run them again after an interruption.
"""

import argparse
import sys
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from urllib.parse import quote

from unseen_river import captions, store
from unseen_river.usgs import NETWORK_ERRORS, BadReply, Client

PHOTO_FILES = "https://usgs-nims-images.s3.amazonaws.com/720"
WORKERS = 4
GIVE_UP_AFTER = 20
BAD_SHARE = 0.10
PROGRESS_EVERY = 500


def fetch(client, cam_id: str, name: str) -> str | None:
    """Download and save one photo. Returns why it is bad, or None if it was saved."""
    try:
        data = client.download(f"{PHOTO_FILES}/{quote(cam_id)}/{quote(name)}")
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            return f"missing ({error.code})"
        raise
    if store.save_photo(store.photo_path(cam_id, name, masked=False), data):
        return None
    return store.photo_problem(data)


def record(bad: dict, photos: list[tuple[str, str]], reason: str) -> None:
    for cam_id, name in photos:
        bad.setdefault(cam_id, {})[name] = reason
    if photos:
        store.write_json(store.DATA / "bad_photos.json", bad)


def download(client) -> int:
    """Fetch every group's photos not yet fetched. Returns how many failed."""
    bad = store.read_json(store.DATA / "bad_photos.json", {})
    wanted = {}
    for group in ("train", "practice", "final"):
        wanted |= store.download_list(group)
    pending = [(cam_id, name) for cam_id, names in wanted.items() for name in names
               if name not in bad.get(cam_id, {})
               and not store.photo_path(cam_id, name, masked=False).exists()]
    print(f"{len(pending)} photos to download.", flush=True)

    failed = in_a_row = refusals = 0
    held = []  # refused with a 403: bad only if the run turns out not to be blocked
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(fetch, client, *photo): photo for photo in pending}
        for number, future in enumerate(as_completed(futures), 1):
            cam_id, name = futures[future]
            try:
                reason = future.result()
            except (*NETWORK_ERRORS, BadReply) as error:
                failed += 1
                if isinstance(error, urllib.error.HTTPError) and error.code == 401:
                    refusals += 1
                    in_a_row = 0
                else:
                    in_a_row += 1
                print(f"failed, left for the next run: {name}: {error!r}", flush=True)
            else:
                in_a_row = 0
                if reason == "missing (403)":
                    held.append((cam_id, name))
                    refusals += 1
                else:
                    if reason in (None, "missing (404)"):
                        record(bad, held, "missing (403)")
                        held, refusals = [], 0
                    if reason:
                        record(bad, [(cam_id, name)], reason)
            if GIVE_UP_AFTER in (in_a_row, refusals):
                pool.shutdown(cancel_futures=True)
                what = "refusals (401 or 403)" if refusals == GIVE_UP_AFTER else "failures"
                print(f"Stopping after {GIVE_UP_AFTER} {what} in a row.", flush=True)
                if refusals == GIVE_UP_AFTER:
                    print("The photo storage may be blocking us. None of them were recorded as bad.")
                failed += len(held)
                break
            if number % PROGRESS_EVERY == 0:
                print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {number}/{len(pending)}", flush=True)
        else:
            record(bad, held, "missing (403)")

    summarize(wanted, bad)
    print(f"Done: {failed} downloads failed.")
    return failed


def summarize(wanted: dict[str, list[str]], bad: dict[str, dict[str, str]]) -> None:
    reasons = Counter()
    for cam_id, names in wanted.items():
        found = [bad[cam_id][name] for name in names if name in bad.get(cam_id, {})]
        reasons.update(found)
        if len(found) > BAD_SHARE * len(names):
            print(f"more than {BAD_SHARE:.0%} bad: {cam_id} ({len(found)} of {len(names)})")
    for reason, count in sorted(reasons.items()):
        print(f"bad photos, {reason}: {count}")


def cover() -> int:
    """Cover training and practice photos. Returns how many aren't downloaded yet."""
    bad = store.read_json(store.DATA / "bad_photos.json", {})
    covered = missing = 0
    for group in ("train", "practice"):
        for cam_id, names in store.download_list(group).items():
            for name in names:
                if name in bad.get(cam_id, {}) or store.photo_path(cam_id, name, masked=True).exists():
                    continue
                if not store.photo_path(cam_id, name, masked=False).exists():
                    missing += 1
                    continue
                captions.cover_photo(cam_id, name)
                covered += 1
                if covered % PROGRESS_EVERY == 0:
                    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {covered} covered", flush=True)
    print(f"Done: {covered} photos covered, not downloaded yet: {missing}.")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the photos, then cover their writing.")
    parser.add_argument("step", choices=("download", "cover"))
    args = parser.parse_args()
    sys.exit(1 if (download(Client()) if args.step == "download" else cover()) else 0)


if __name__ == "__main__":
    main()
