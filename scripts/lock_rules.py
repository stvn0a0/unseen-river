"""Lock the split, the scoring code and the rules: writes rules/LOCK.txt.

Run once, after step 3 and before any training. Commit the result.
"""

import sys
from pathlib import Path

from unseen_river import lock

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    try:
        text = lock.write(ROOT)
    except FileExistsError:
        sys.exit(f"{lock.LOCK_FILE} already exists: the rules are locked.")
    except FileNotFoundError as error:
        sys.exit(f"Nothing locked, a file is missing: {error.filename}")
    lock.check(ROOT)
    print(text, end="")


if __name__ == "__main__":
    main()
