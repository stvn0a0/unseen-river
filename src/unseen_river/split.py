"""Which cameras train the model, which are for practice and which make the final test.

Whole river basins (USGS 4-digit codes) stay together, because cameras on
neighboring rivers share storms.
"""

import random

# A camera is tested only if its level moved at least this many feet.
MIN_CHANGE = 1.0


def level_change(levels) -> float:
    """Highest level minus lowest, rounded so that 5.3 - 4.3 counts as 1.0."""
    return round(float(max(levels) - min(levels)), 4)


def make_split(
    cams: list[dict], pilot_sites: set[str], practice_max: int = 70, seed: int = 2026
) -> dict[str, list[str]]:
    """Camera ids of each group: "train", "practice", "final" and "dropped".

    Each camera is a dict with cam_id, site, huc4 and level_change. One whose
    level_change is None was found to be unusable: it goes in no group, but
    still counts when deciding which basins hold a pilot site.

    1. Basins with no pilot site go to final.
    2. The other basins are shuffled with the seed. Each in turn goes to
       practice if it has a camera that moved MIN_CHANGE or more and those
       cameras keep practice at practice_max or fewer, and otherwise to train.
    3. Practice and final cameras that moved less are dropped. Train keeps all.
    """
    basins: dict[str, list[dict]] = {}
    for cam in cams:
        if cam["level_change"] is not None:
            basins.setdefault(cam["huc4"], []).append(cam)
    pilot_basins = {cam["huc4"] for cam in cams if cam["site"] in pilot_sites}

    split = {"train": [], "practice": [], "final": [], "dropped": []}

    def test_with(group: str, members: list[dict]) -> None:
        for cam in members:
            split[group if cam["level_change"] >= MIN_CHANGE else "dropped"].append(cam["cam_id"])

    for basin in sorted(set(basins) - pilot_basins):
        test_with("final", basins[basin])

    shuffled = sorted(set(basins) & pilot_basins)
    random.Random(seed).shuffle(shuffled)
    for basin in shuffled:
        moving = sum(cam["level_change"] >= MIN_CHANGE for cam in basins[basin])
        if moving and len(split["practice"]) + moving <= practice_max:
            test_with("practice", basins[basin])
        else:
            split["train"] += [cam["cam_id"] for cam in basins[basin]]

    return {group: sorted(ids) for group, ids in split.items()}
