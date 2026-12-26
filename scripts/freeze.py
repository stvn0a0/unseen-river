"""Freeze everything the final test uses: writes rules/FREEZE.json and rules/FREEZE.txt, once.

Run it after a fresh rehearsal has passed, and commit both files:

    .venv/Scripts/python.exe scripts/freeze.py
    .venv/Scripts/python.exe scripts/freeze.py --after-fix

It refuses if anything the rehearsal used has changed since. It checks every
original final photo for being broken or blank, which takes some minutes, and
refuses if it finds one that isn't recorded as bad. It also refuses if a final
sample has no usable time, name or level, and says only how many.

--after-fix is only for a final run that a bug in the code has stopped (see
rules/RULES.md), and only while there is no result. It writes FREEZE.txt again if nothing but code has changed and
rules/fixes.json has the reason. FREEZE.json stays as it is.
"""

import argparse
import sys

from unseen_river import freeze, lock, ready, store


def freeze_once() -> None:
    if (store.ROOT / freeze.FREEZE_FILE).exists():
        raise ready.NotReady(f"{freeze.FREEZE_FILE} already exists: it is written once")
    ready.check_rehearsed()
    store.write_json(store.ROOT / freeze.STATE_FILE, freeze.state())
    lock.write_once(store.ROOT / freeze.FREEZE_FILE, lock.listing(store.ROOT, freeze.names(store.ROOT)))


def freeze_after_fix() -> None:
    ready.check_unfinished()
    ready.check_no_result()
    stopped = ready.read_started()[0][-1]
    ready.fix_reason(stopped["commit"])
    ready.check_rehearsed()
    listing = lock.listing(store.ROOT, freeze.names(store.ROOT))
    ready.check_only_code_changed(stopped, listing)
    ready.check_data(store.read_object(store.ROOT / freeze.STATE_FILE, "versions", "models", "cameras"))
    store.write_atomically(store.ROOT / freeze.FREEZE_FILE, lambda file: file.write(listing.encode()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Freeze everything the final test uses.", allow_abbrev=False)
    parser.add_argument("--after-fix", action="store_true", help="freeze fixed code while the final test is stopped")
    args = parser.parse_args(argv)
    try:
        with ready.refusing("the files to freeze can't be read"):
            lock.check(store.ROOT)
            (freeze_after_fix if args.after_fix else freeze_once)()
            freeze.check_files(store.ROOT)
    except ready.NotReady as error:
        sys.exit(f"Nothing frozen: {error}")
    print((store.ROOT / freeze.FREEZE_FILE).read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
