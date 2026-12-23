"""Freeze everything the final test uses: writes rules/FREEZE.txt, once.

Run it after the last rehearsal, and commit the result:

    .venv/Scripts/python.exe scripts/freeze.py

It refuses if anything has changed since the rehearsal that passed last.
"""

import argparse
import sys

from unseen_river import final, freeze, lock, store


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Freeze everything the final test uses.").parse_args(argv)
    root = store.ROOT
    try:
        lock.check(root)
        text = freeze.listing(root)
    except (lock.LockBroken, FileNotFoundError) as error:
        sys.exit(f"Nothing frozen: {error}")
    passed = final.rehearsal_folder() / final.PASSED
    if not passed.exists() or passed.read_bytes() != text.encode():
        sys.exit("Nothing frozen: no rehearsal has passed with these very files. "
                 "Run scripts/07_final_test.py --rehearse first.")
    try:
        lock.write_once(root / freeze.FREEZE_FILE, text)
    except FileExistsError:
        sys.exit(f"{freeze.FREEZE_FILE} already exists: it is written once.")
    freeze.check(root)
    print(text, end="")


if __name__ == "__main__":
    main()
