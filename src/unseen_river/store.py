"""Reading and writing the project's files."""

import json
import os
from pathlib import Path


def write_atomically(path: Path, write) -> None:
    """Fill a temporary file with write(file), then rename it over path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as file:
        write(file)
    os.replace(part, path)


def write_json(path: Path, value) -> None:
    """Write value with sorted keys, so the same value always gives the same bytes."""
    text = json.dumps(value, indent=1, sort_keys=True)
    write_atomically(path, lambda file: file.write(text.encode()))


def read_json(path: Path, default):
    """The file's content, or default if there is no file."""
    # Read in one go: Windows can't replace a file that is open elsewhere.
    return json.loads(path.read_bytes()) if path.exists() else default
