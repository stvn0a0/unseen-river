"""Step 4: download the photos, then cover the writing on them.

    python scripts/04_photos.py download
    python scripts/04_photos.py cover

"download" fetches the 720-pixel photos of all three groups and only checks that
each is whole and not blank. A photo that is broken, blank or not on the server
goes in data/bad_photos.json and is left out from then on. Any other failure is
tried again on the next run.

A 401 or 403 may mean we are being blocked, not that one photo is missing, so
these are held back. One that gets through, or a 404, shows we aren't: those held
are recorded and the count starts again. At GIVE_UP_AFTER in a row, and when a run
ends, they are recorded only if a photo already saved can be fetched again just
then, which covers a camera whose photos are all refused. If it can't, none of
them are recorded, and at GIVE_UP_AFTER the run stops. It also stops at
GIVE_UP_AFTER once MAX_CHECKS such checks have passed in one run, because the
server may then be refusing part of what we ask for. No more than WORKERS
requests are ever out at once, that check included.

"cover" saves a copy of every training and practice photo with its writing
painted over. Final-test photos are covered only by the final-test script.
It leaves existing copies alone, so delete data/photos/masked after changing any
caption setting.

Both leave finished photos alone, so run them again after an interruption.
"""

import argparse
import sys
import threading
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from urllib.parse import quote

from unseen_river import captions, store
from unseen_river.usgs import NETWORK_ERRORS, BadReply, Client, http_get

PHOTO_FILES = "https://usgs-nims-images.s3.amazonaws.com/720"
WORKERS = 4
BATCH = 100  # downloads queued at once
GIVE_UP_AFTER = 20
MAX_CHECKS = 10  # passed checks in the middle of one run, so 200 refused photos
BAD_SHARE = 0.10
PROGRESS_EVERY = 500


class Stopped(Exception):
    """The run is ending, so a download that is waiting gives up."""


class DiskError(Exception):
    """A downloaded photo couldn't be saved."""


def stoppable_client(get=http_get) -> tuple[Client, threading.Event]:
    """A client whose waits end, raising Stopped, once the event is set.

    It has at most WORKERS requests out at once, however many threads use it.
    """
    stop = threading.Event()
    slots = threading.BoundedSemaphore(WORKERS)

    def limited(url: str) -> bytes:
        with slots:  # held for one request only, never while waiting to try again
            return get(url)

    def pause(seconds: float) -> None:
        if stop.wait(seconds):
            raise Stopped

    return Client(get=limited, sleep=pause), stop


def photo_url(cam_id: str, name: str) -> str:
    return f"{PHOTO_FILES}/{quote(cam_id)}/{quote(name)}"


def fetch(client, cam_id: str, name: str) -> str | None:
    """Download and save one photo. Returns why it is bad, or None if it was saved."""
    try:
        data = client.download(photo_url(cam_id, name))
    except urllib.error.HTTPError as error:
        if error.code in (401, 403, 404):
            return f"missing ({error.code})"
        raise
    try:
        saved = store.save_photo(store.photo_path(cam_id, name, masked=False), data)
    except OSError as error:  # not the network's fault
        raise DiskError(str(error)) from error
    return None if saved else store.photo_problem(data)


def record(bad: dict, photos: list[tuple[str, str, str]]) -> None:
    """Add (camera, name, reason) entries to data/bad_photos.json."""
    for cam_id, name, reason in photos:
        bad.setdefault(cam_id, {})[name] = reason
    if photos:
        store.write_json(store.DATA / "bad_photos.json", bad)


def still_works(client, wanted: dict[str, list[str]]) -> bool:
    """True if a photo saved earlier can be fetched right now, so we aren't blocked."""
    saved = next(((cam_id, name) for cam_id, names in wanted.items() for name in names
                  if store.photo_path(cam_id, name, masked=False).exists()), None)
    if saved is None:
        return False
    try:
        return store.photo_problem(client.download(photo_url(*saved))) is None
    except (*NETWORK_ERRORS, BadReply):
        return False


def in_batches(pool, client, pending: list[tuple[str, str]]):
    """Yield ((camera, name), future) as downloads finish, queueing BATCH at a time."""
    for first in range(0, len(pending), BATCH):
        futures = {pool.submit(fetch, client, *photo): photo for photo in pending[first:first + BATCH]}
        for future in as_completed(futures):
            yield futures[future], future


def download(client, stop: threading.Event | None = None) -> int:
    """Fetch every group's photos not yet fetched. Returns how many failed.

    stop is set when the run ends, to cut short the client's waits.
    """
    stop = stop or threading.Event()
    bad = store.read_json(store.DATA / "bad_photos.json", {})
    wanted = {}
    for group in ("train", "practice", "final"):
        wanted |= store.download_list(group)
    pending = [(cam_id, name) for cam_id, names in wanted.items() for name in names
               if name not in bad.get(cam_id, {})
               and not store.photo_path(cam_id, name, masked=False).exists()]
    print(f"{len(pending)} photos to download.", flush=True)

    failed = in_a_row = refusals = checks_passed = 0
    held = []  # refused with a 401 or 403: bad only if we turn out not to be blocked
    pool = ThreadPoolExecutor(WORKERS)
    try:
        for number, ((cam_id, name), future) in enumerate(in_batches(pool, client, pending), 1):
            try:
                reason = future.result()
            except DiskError as error:
                print(f"Stopping: couldn't save to disk: {error}", flush=True)
                failed += 1 + len(held)
                break
            except (*NETWORK_ERRORS, BadReply) as error:
                failed += 1
                in_a_row += 1
                print(f"failed, left for the next run: {name}: {error!r}", flush=True)
            else:
                in_a_row = 0
                if reason in ("missing (401)", "missing (403)"):
                    held.append((cam_id, name, reason))
                    refusals += 1
                else:
                    if reason in (None, "missing (404)"):
                        record(bad, held)
                        held, refusals = [], 0
                    if reason:
                        record(bad, [(cam_id, name, reason)])
            if refusals == GIVE_UP_AFTER and checks_passed < MAX_CHECKS and still_works(client, wanted):
                checks_passed += 1
                print(f"{refusals} refusals in a row, but a saved photo can still be fetched: "
                      "recorded as bad.", flush=True)
                record(bad, held)
                held, refusals = [], 0
            if GIVE_UP_AFTER in (in_a_row, refusals):
                what = "refusals (401 or 403)" if refusals == GIVE_UP_AFTER else "failures"
                print(f"Stopping after {GIVE_UP_AFTER} {what} in a row.", flush=True)
                if refusals == GIVE_UP_AFTER:
                    if checks_passed == MAX_CHECKS:
                        print(f"A saved photo could still be fetched {MAX_CHECKS} times, but refusals "
                              "keep coming: the server may be partly blocking us.")
                    else:
                        print("The photo storage may be blocking us.")
                    print(f"The last {len(held)} refused photos were not recorded as bad.")
                failed += len(held)
                break
            if number % PROGRESS_EVERY == 0:
                print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {number}/{len(pending)}", flush=True)
        else:
            if held and still_works(client, wanted):
                record(bad, held)
            elif held:
                print(f"{len(held)} refused photos not recorded as bad: no saved photo could be "
                      "fetched again, so we may be blocked.")
                failed += len(held)
    finally:  # also on an error or Ctrl+C: drop what's queued and don't wait out trouble
        stop.set()
        pool.shutdown(cancel_futures=True)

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
    print(f"bad photos: {reasons.total()} of {sum(len(names) for names in wanted.values())}")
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
                try:
                    captions.cover_photo(cam_id, name)
                except (OSError, ValueError, SyntaxError):
                    original = store.photo_path(cam_id, name, masked=False)
                    problem = store.photo_problem(original.read_bytes())
                    if not problem:  # the original is fine, so something else is wrong
                        raise
                    record(bad, [(cam_id, name, problem)])
                    print(f"unreadable, recorded as bad: {name}", flush=True)
                    continue
                covered += 1
                if covered % PROGRESS_EVERY == 0:
                    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {covered} covered", flush=True)
    print(f"Done: {covered} photos covered, not downloaded yet: {missing}.")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the photos, then cover their writing.")
    parser.add_argument("step", choices=("download", "cover"))
    args = parser.parse_args()
    sys.exit(1 if (download(*stoppable_client()) if args.step == "download" else cover()) else 0)


if __name__ == "__main__":
    main()
