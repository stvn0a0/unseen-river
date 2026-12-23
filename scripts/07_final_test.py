"""Step 7: the final test, run once.

    .venv/Scripts/python.exe -u scripts/07_final_test.py --rehearse
    .venv/Scripts/python.exe -u scripts/07_final_test.py
    .venv/Scripts/python.exe -u scripts/07_final_test.py --resume

--rehearse does everything on the practice cameras, writes only under data/, and
fails unless its numbers are those of the practice steps. It can be run any
number of times. After the last one, scripts/freeze.py freezes what it used.

Without an option it is the real test. It checks that everything is locked,
frozen, committed and there (final.check_ready), writes results/final/STARTED.txt
and only then opens the final-test cameras. From then on it can't be started
again. If it is stopped before it has written RESULT.md, --resume goes on from
the last saved step, from the same commit and freeze only.

It needs the graphics card with 12 GB free.
"""

import argparse
import functools
import shutil
import sys
from datetime import UTC, datetime

from unseen_river import baselines, final, freeze, lock, store

say = functools.partial(print, flush=True)


def say_rehearsal(text: str) -> None:
    for line in str(text).splitlines():
        say(f"REHEARSAL: {line}")


def rehearse() -> None:
    say_rehearsal("on practice cameras. This is not the final test.")
    try:
        lock.check(store.ROOT)
        used = freeze.listing(store.ROOT)
        baselines.check_card()
        final.check_photos("practice")
    except (lock.LockBroken, FileNotFoundError, RuntimeError, final.NotReady) as error:
        sys.exit(f"REHEARSAL not started: {error}")
    out = final.rehearsal_folder()
    if out.exists():
        shutil.rmtree(out)
    frozen = final.load_frozen()
    details = final.run("practice", out, frozen, {}, say_rehearsal)
    different = final.differences(details, frozen)
    if different:
        sys.exit("REHEARSAL FAILED: these numbers are not those of the practice steps:\n" + "\n".join(different))
    if freeze.listing(store.ROOT) != used:
        sys.exit("REHEARSAL FAILED: a file it uses was changed while it ran.")
    store.write_atomically(out / final.PASSED, lambda file: file.write(used.encode()))
    say_rehearsal(f"passed. Every number is that of the practice steps, within {final.TOLERANCE:g}.")


def final_test(resuming: bool) -> None:
    try:
        now = final.check_ready(resuming)
        try:
            frozen = final.load_frozen()
        except Exception as error:
            raise final.NotReady(f"the frozen methods can't be loaded: {error!r}") from error
    except final.NotReady as error:
        sys.exit(f"The final test did not run: {error}. Nothing was unlocked or written.")

    out = final.final_folder()
    if not resuming:
        started = f"started {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}\n" + "".join(
            f"{what} {value}\n" for what, value in now.items())
        store.write_atomically(out / final.STARTED, lambda file: file.write(started.encode()))
    store.unlock_final()
    try:
        final.run("final", out, frozen, now, say)
    except BaseException:
        say("The final test stopped before its end. What it had saved is kept: go on with --resume.")
        raise
    say(f"Wrote {out / final.PAGE} and {final.DETAILS}. Commit everything in results/final.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The final test, run once.", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rehearse", action="store_true", help="use the practice cameras, and unlock nothing")
    mode.add_argument("--resume", action="store_true", help="go on with a final test that was stopped")
    args = parser.parse_args(argv)
    if args.rehearse:
        rehearse()
    else:
        final_test(args.resume)


if __name__ == "__main__":
    main()
