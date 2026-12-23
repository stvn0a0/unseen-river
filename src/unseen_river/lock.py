"""Checksums that hold the split, the scoring code and the rules still.

scripts/lock_rules.py writes rules/LOCK.txt once. Later steps call check()
before they rely on any locked file.
"""

import hashlib
from pathlib import Path

LOCKED = ("rules/RULES.md", "rules/split.json", "src/unseen_river/score.py", "src/unseen_river/verdict.py")
LOCK_FILE = "rules/LOCK.txt"


class LockBroken(Exception):
    """The lock is missing, incomplete, or a locked file has changed."""


def _checksum(path: Path) -> str:
    """SHA-256 of the file with its line endings as LF, the same on every computer."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(root: Path) -> str:
    """Lock the files under root and return the lock's text.

    Raises FileExistsError if there is a lock already, and FileNotFoundError if a
    file to lock is missing.
    """
    text = "".join(f"{_checksum(root / name)}  {name}\n" for name in LOCKED)
    with open(root / LOCK_FILE, "xb") as file:
        file.write(text.encode())
    return text


def check(root: Path) -> None:
    """Raise LockBroken unless every locked file under root is as it was locked."""
    lock = root / LOCK_FILE
    if not lock.exists():
        raise LockBroken(f"{LOCK_FILE} is missing")
    try:
        locked = dict(line.split("  ", 1)[::-1] for line in lock.read_text(encoding="utf-8").splitlines())
    except ValueError as error:
        raise LockBroken(f"{LOCK_FILE} has a line that can't be read") from error
    if set(locked) != set(LOCKED):
        raise LockBroken(f"{LOCK_FILE} does not list exactly: {', '.join(LOCKED)}")
    for name in LOCKED:
        path = root / name
        if not path.exists():
            raise LockBroken(f"{name} is missing")
        if _checksum(path) != locked[name]:
            raise LockBroken(f"{name} has changed since it was locked")
