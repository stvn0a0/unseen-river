"""Step 4: download the photos, then cover the writing on them.

    python scripts/04_photos.py download
    python scripts/04_photos.py cover

"download" fetches the 720-pixel photos of all three groups and only checks that
each is whole and not blank. A photo that is broken, blank or not on the server
goes in data/bad_photos.json and is left out from then on. Any other failure is
tried again on the next run.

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


def download(client) -> int:
    """Fetch every group's photos not yet fetched. Returns how many failed."""
    bad_file = store.DATA / "bad_photos.json"
    bad = store.read_json(bad_file, {})
    wanted = {}
    for group in ("train", "practice", "final"):
        wanted |= store.download_list(group)
    pending = [(cam_id, name) for cam_id, names in wanted.items() for name in names
               if name not in bad.get(cam_id, {})
               and not store.photo_path(cam_id, name, masked=False).exists()]
    print(f"{len(pending)} photos to download.", flush=True)

    failed = in_a_row = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(fetch, client, *photo): photo for photo in pending}
        for number, future in enumerate(as_completed(futures), 1):
            cam_id, name = futures[future]
            try:
                reason = future.result()
            except (*NETWORK_ERRORS, BadReply) as error:
                failed += 1
                in_a_row += 1
                print(f"failed, left for the next run: {name}: {error!r}", flush=True)
            else:
                in_a_row = 0
                if reason:
                    bad.setdefault(cam_id, {})[name] = reason
                    store.write_json(bad_file, bad)
            if in_a_row == GIVE_UP_AFTER:
                pool.shutdown(cancel_futures=True)
                print(f"Stopping after {GIVE_UP_AFTER} failures in a row.", flush=True)
                break
            if number % PROGRESS_EVERY == 0:
                print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {number}/{len(pending)}", flush=True)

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
