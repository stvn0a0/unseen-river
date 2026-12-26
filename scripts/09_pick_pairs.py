"""Step 9: pick the pairs of the game, by the rule in rules/GAME.md.

    .venv/Scripts/python.exe scripts/09_pick_pairs.py

Writes data/game/pairs.json, which has the answers and isn't in git. It reads
the final cameras' photo times and gauge levels, so it waits until the final
test has its result. The draw is the same every time.
"""

import argparse
import sys

from unseen_river import game_pairs, store


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Pick the pairs of the game.").parse_args(argv)
    if not (store.ROOT / "results" / "final" / "RESULT.md").exists():
        sys.exit("The final test has no result yet, and its cameras stay closed until then.")
    store.unlock_final()
    cameras = {cam.cam_id: [dict(time=str(time), name=name, level=float(level))
                            for time, name, level in zip(cam.times, cam.names, cam.levels, strict=True)]
               for cam in store.records("final")}
    pairs = [pair._asdict() for pair in game_pairs.pick(cameras)]
    path = store.DATA / "game" / "pairs.json"
    if store.read_json(path, pairs) != pairs:
        sys.exit(f"{path} already holds other pairs. They stay: a second draw could be a choice.")
    store.write_json(path, pairs)
    having = sum(bool(game_pairs.eligible(samples)) for samples in cameras.values())
    print(f"{len(pairs)} pairs from {len({pair['cam_id'] for pair in pairs})} cameras; {having} cameras had one.")


if __name__ == "__main__":
    main()
