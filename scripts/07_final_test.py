"""Step 7: the final test, run once.

    .venv/Scripts/python.exe -u scripts/07_final_test.py --rehearse
    .venv/Scripts/python.exe -u scripts/07_final_test.py --rehearse-fresh
    .venv/Scripts/python.exe -u scripts/07_final_test.py
    .venv/Scripts/python.exe -u scripts/07_final_test.py --resume

--rehearse does everything on the practice cameras, writes only under data/, and
fails unless its numbers are those of the practice steps. It can be run any
number of times. --rehearse-fresh takes nothing from the covered copies and
caches in data/: it makes them all again in data/rehearsal/fresh, and takes
made-up odd photos through every model too. That takes long. If it is stopped,
running it again goes on, unless a file it uses has changed. scripts/freeze.py
needs one that has passed.

Without an option it is the real test. It makes every check in ready.py, writes
results/final/STARTED.txt and only then opens the final-test cameras. From then
on it can't be started again. If it is stopped before it has written RESULT.md,
--resume goes on from the last saved step. If a bug in the code stopped it, see
"The final test, read once" in rules/RULES.md: fix it, write the reason in
rules/fixes.json, run --rehearse-fresh and scripts/freeze.py --after-fix, commit,
and then --resume.

It needs the graphics card with 12 GB free, and fetches nothing from the internet.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"  # before anything imports huggingface_hub

import argparse
import contextlib
import functools
import shutil
import sys
from datetime import UTC, datetime

from unseen_river import baselines, captions, final, freeze, lock, ready, rehearsal, store

say = functools.partial(print, flush=True)


def say_rehearsal(text: str) -> None:
    for line in str(text).splitlines():
        say(f"REHEARSAL: {line}")


def rehearse(fresh: bool) -> None:
    say_rehearsal("on practice cameras. This is not the final test.")
    try:
        with ready.refusing("the rehearsal can't be prepared"):
            lock.check(store.ROOT)
            used = freeze.used(store.ROOT)
            captions.check_version()  # before an old rehearsal is deleted. A fresh one is compared with these copies
            baselines.check_card()
            ready.check_photos("practice")
            frozen = final.load_frozen()
            rehearsal.practice_results(frozen)  # now, and not after hours of work
    except ready.NotReady as error:
        sys.exit(f"REHEARSAL not started: {error}")
    out = rehearsal.folder(fresh)
    going_on = (fresh and not (out / rehearsal.PASSED).exists() and not (out / final.PAGE).exists()
                and store.read_json(out / rehearsal.USED, None) == used)
    if out.exists() and not going_on:
        shutil.rmtree(out)
    store.write_json(out / rehearsal.USED, used)

    covered = []
    with store.derived_in(out / "derived") if fresh else contextlib.nullcontext():
        if fresh:
            try:
                rehearsal.try_odd_photos(frozen, say_rehearsal)
            except Exception as error:
                sys.exit(f"REHEARSAL FAILED on made-up odd photos: {error!r}")
        details = final.run("practice", out, frozen, say_rehearsal, {})
        if fresh:
            covered = rehearsal.covered_differently()
    different = rehearsal.differences(details, frozen)
    if covered:
        different.insert(0, f"{len(covered)} covered photo{' is' if len(covered) == 1 else 's are'} not the same as in "
                            f"data/photos/masked: {', '.join(covered[:rehearsal.SHOWN])}")
    if different:
        sys.exit("REHEARSAL FAILED: it did not give what the practice steps gave:\n" + "\n".join(different))
    if freeze.used(store.ROOT) != used:
        sys.exit("REHEARSAL FAILED: a file it uses was changed while it ran.")
    if fresh:
        store.write_json(out / rehearsal.PASSED, used)
    say_rehearsal(f"passed. Every number is that of the practice steps, within {rehearsal.TOLERANCE:g}.")


def write_started(start: ready.Start) -> None:
    """Name the current version of the code in STARTED.txt, after those it names already."""
    path = final.final_folder() / final.STARTED
    before = path.read_text(encoding="utf-8") if path.exists() else ""
    text = before + ready.started_text(start, f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}")
    store.write_atomically(path, lambda file: file.write(text.encode()))


def say_how_to_go_on() -> None:
    """After a run has stopped: whether --resume can go on, as far as a quick look at the files and git tells."""
    if (final.final_folder() / final.PAGE).exists():
        say("The final test has finished, though an error came after that.")
        return
    try:
        ready.check_project(resuming=True)
    except ready.NotReady as error:
        say(f"The final test stopped before its end. What it had saved is kept, but --resume can't go on yet: {error}")
    else:
        say("The final test stopped before its end. What it had saved is kept: go on with --resume. It checks the "
            "photos, the models, the software and the graphics card before it goes on, and may still refuse. If the "
            "error is a bug in the code it will come again: then see rules/RULES.md.")


def final_test(resuming: bool) -> None:
    try:
        start = ready.check_ready(resuming)
    except ready.NotReady as error:
        sys.exit(f"The final test did not run: {error}. Nothing was unlocked or written.")
    if start.new:
        write_started(start)
    store.unlock_final()
    try:
        final.run("final", final.final_folder(), start.frozen, say,
                  dict(versions=start.versions, fixes=start.fixes), start.cameras)
    except BaseException:
        say_how_to_go_on()
        raise
    say(f"Wrote {final.final_folder() / final.PAGE} and {final.DETAILS}. Commit everything in results/final.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The final test, run once.", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rehearse", action="store_true", help="use the practice cameras, and unlock nothing")
    mode.add_argument("--rehearse-fresh", action="store_true",
                      help="the same without anything from data/photos/masked or data/cache")
    mode.add_argument("--resume", action="store_true", help="go on with a final test that was stopped")
    args = parser.parse_args(argv)
    if args.rehearse or args.rehearse_fresh:
        rehearse(args.rehearse_fresh)
    else:
        final_test(args.resume)


if __name__ == "__main__":
    main()
