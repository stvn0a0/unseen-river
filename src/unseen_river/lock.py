"""Checksums that hold the split, the scoring code and the rules still.

scripts/lock_rules.py writes rules/LOCK.txt once. Later steps call check()
before they rely on any locked file. freeze.py uses the same kind of list.
"""

import hashlib
from pathlib import Path

LOCKED = ("rules/RULES.md", "rules/split.json", "src/unseen_river/score.py", "src/unseen_river/verdict.py")
LOCK_FILE = "rules/LOCK.txt"
TEXT = (".json", ".md", ".py", ".txt")


class LockBroken(Exception):
    """The list is missing, incomplete, or a file on it has changed."""


def checksum(path: Path) -> str:
    """SHA-256 of the file. A text file's line endings count as LF, so it is the same on every computer."""
    if path.suffix in TEXT:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def listing(root: Path, names) -> str:
    """One line per file under root: its checksum and its name. Raises FileNotFoundError if one is missing."""
    return "".join(f"{checksum(root / name)}  {name}\n" for name in names)


def parse(text: str) -> dict[str, str]:
    """The checksum of each name in a listing. Raises ValueError if a line can't be read."""
    return dict(line.split("  ", 1)[::-1] for line in text.splitlines())


def write_once(path: Path, text: str) -> None:
    """Raises FileExistsError if the file is there already."""
    with open(path, "xb") as file:
        file.write(text.encode())


def check_listing(root: Path, list_file: str, names) -> None:
    """Raise LockBroken unless list_file lists exactly these files, and each is as it was then."""
    path = root / list_file
    if not path.exists():
        raise LockBroken(f"{list_file} is missing")
    try:
        locked = parse(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise LockBroken(f"{list_file} has a line that can't be read") from error
    if set(locked) != set(names):
        raise LockBroken(f"{list_file} does not list exactly the files it should: "
                         f"see {', '.join(sorted(set(locked) ^ set(names)))}")
    for name in names:
        if not (root / name).exists():
            raise LockBroken(f"{name} is missing")
        if checksum(root / name) != locked[name]:
            raise LockBroken(f"{name} has changed since it was locked in {list_file}")


def write(root: Path) -> str:
    """Lock the files under root and return the lock's text.

    Raises FileExistsError if there is a lock already, and FileNotFoundError if a
    file to lock is missing.
    """
    text = listing(root, LOCKED)
    write_once(root / LOCK_FILE, text)
    return text


def check(root: Path) -> None:
    """Raise LockBroken unless every locked file under root is as it was locked."""
    check_listing(root, LOCK_FILE, LOCKED)
