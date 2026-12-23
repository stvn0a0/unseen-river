"""Step 6d: fit the simple methods once more and save them for the final test.

Fits the season methods, brightness and the small layer on the training cameras,
as step 5 did, and saves each in data/fitted. The final test loads them, so that
nothing is fitted then. The rehearsal shows that they give step 5's numbers. Run
it after step 6:

    .venv/Scripts/python.exe scripts/06d_fit.py

It needs the graphics card with 12 GB free only if features are missing from data/cache.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

from unseen_river import final, freeze, store

# Step 6b refuses a decision that is out of date.
_SPEC = importlib.util.spec_from_file_location("shortcut_step", Path(__file__).with_name("06b_shortcuts.py"))
shortcut_step = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(shortcut_step)


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Fit and save the simple methods.").parse_args(argv)
    if (store.ROOT / freeze.FREEZE_FILE).exists():
        sys.exit(f"{freeze.FREEZE_FILE} exists: the fitted methods are frozen and stay as they are.")
    _, settings, train, _ = shortcut_step.current_decision()
    for name, method in final.simple_methods(settings).items():
        if name in freeze.FITTED:
            method.fit(train)
            path = freeze.fitted_file(store.ROOT, name)
            method.save_fit(path)
            print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
