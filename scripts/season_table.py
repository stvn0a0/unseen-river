"""The time-of-year guess for the live record, as a table: record/season.json.

    .venv/Scripts/python.exe scripts/season_table.py

It is method 2 of the final test, the stronger of the two guesses, as fitted and
frozen for it: 366 numbers for each final camera, one for each day of the year.
Only their order means something.
"""

import json
from pathlib import Path

import numpy as np

from unseen_river import baselines, game_pairs, store

OUT = Path(__file__).resolve().parents[1] / "record" / "season.json"


def main() -> None:
    game_pairs.open_final_cameras()
    guess = baselines.SeasonNear()
    guess.load_fit(store.DATA / "fitted" / "season_near.npz")
    table = {}
    for cam in store.records("final"):
        noon = np.timedelta64(round((12 - cam.lon / 15) * 3600), "s")  # by the sun at the camera
        cam.times = np.arange("2028-01-01", "2029-01-01", dtype="datetime64[D]").astype("datetime64[s]") + noon
        cam.names = [str(day) for day in range(len(cam.times))]
        assert list(baselines.local_day_of_year(cam.times, cam.lon)) == list(range(1, 367))
        table[cam.cam_id] = [round(float(value), 5) for value in guess.predict(cam)]
    rows = ",\n".join(f"{json.dumps(cam_id)}: {json.dumps(row, separators=(',', ':'))}" for cam_id, row in table.items())
    OUT.write_text(f"{{\n{rows}\n}}\n", encoding="utf-8", newline="\n")
    print(f"Wrote {OUT}: {len(table)} cameras")


if __name__ == "__main__":
    main()
