"""Which cameras train the model, which are for practice and which make the final test."""

from unseen_river.split import level_change, make_split

GROUPS = ("train", "practice", "final", "dropped")


def cameras():
    """60 cameras, three in each of 20 basins. Every third basin's first camera,
    and every fourth camera overall, has a level that barely moved."""
    return [
        dict(cam_id=f"cam{n:02}", site=f"site{n:02}", huc4=f"{n // 3 + 1:04}",
             level_change=0.5 if n % 4 == 0 else 2.0)
        for n in range(60)
    ]


# One pilot camera in each of the first 12 basins, so 8 basins go to the final test.
PILOT = {f"site{n:02}" for n in range(0, 36, 3)}
PILOT_BASINS = {f"{b:04}" for b in range(1, 13)}


def by_id(cams):
    return {c["cam_id"]: c for c in cams}


def basins(cams, ids):
    return {by_id(cams)[i]["huc4"] for i in ids}


def test_every_camera_is_in_exactly_one_group():
    split = make_split(cameras(), PILOT, practice_max=12)
    assert set(split) == set(GROUPS)
    assert sorted(i for group in GROUPS for i in split[group]) == sorted(by_id(cameras()))
    assert all(split[group] == sorted(split[group]) for group in GROUPS)


def test_no_basin_is_in_two_groups():
    cams = cameras()
    split = make_split(cams, PILOT, practice_max=12)
    train, practice, final = (basins(cams, split[g]) for g in ("train", "practice", "final"))
    assert train and practice and final
    assert not (train & practice or train & final or practice & final)


def test_final_is_every_moving_camera_of_the_basins_without_a_pilot_camera():
    cams = cameras()
    split = make_split(cams, PILOT, practice_max=12)
    assert not basins(cams, split["final"]) & PILOT_BASINS
    assert split["final"] == sorted(
        c["cam_id"] for c in cams if c["huc4"] not in PILOT_BASINS and c["level_change"] >= 1.0)


def test_still_cameras_are_dropped_from_the_tests_and_kept_for_training():
    cams = cameras()
    split = make_split(cams, PILOT, practice_max=12)
    tested = basins(cams, split["practice"]) | ({c["huc4"] for c in cams} - PILOT_BASINS)
    for cam in cams:
        if cam["level_change"] < 1.0:
            where = "dropped" if cam["huc4"] in tested else "train"
            assert cam["cam_id"] in split[where]
    assert any(by_id(cams)[i]["level_change"] < 1.0 for i in split["train"])
    assert all(by_id(cams)[i]["level_change"] < 1.0 for i in split["dropped"])


def test_a_change_of_exactly_one_foot_counts():
    cams = [
        dict(cam_id="one", site="a", huc4="0001", level_change=1.0),
        dict(cam_id="less", site="b", huc4="0001", level_change=0.9999),
    ]
    split = make_split(cams, set())
    assert (split["final"], split["dropped"]) == (["one"], ["less"])


def test_level_change_is_highest_minus_lowest_as_the_gauge_reads_it():
    assert level_change([4.8, 5.3, 4.3]) == 1.0  # 5.3 - 4.3 is 0.9999999999999996
    assert level_change([2.0, 2.0]) == 0.0


def test_practice_takes_whole_basins_up_to_its_limit():
    cams = cameras()
    for limit in (0, 5, 12, 70):
        split = make_split(cams, PILOT, practice_max=limit)
        assert len(split["practice"]) <= limit
        # Every basin left to training would have gone over the limit.
        for basin in basins(cams, split["train"]):
            moving = sum(c["huc4"] == basin and c["level_change"] >= 1.0 for c in cams)
            assert len(split["practice"]) + moving > limit


def test_the_same_seed_gives_the_same_split_whatever_the_order():
    first = make_split(cameras(), PILOT, practice_max=12, seed=7)
    assert make_split(cameras()[::-1], set(sorted(PILOT, reverse=True)), practice_max=12, seed=7) == first
    others = [make_split(cameras(), PILOT, practice_max=12, seed=s)["practice"] for s in range(5)]
    assert len({tuple(p) for p in others}) > 1


def test_an_unusable_pilot_camera_still_keeps_its_basin_out_of_the_final_test():
    cams = cameras()
    plain = make_split(cams, PILOT)
    assert "cam59" in plain["final"]
    unusable = dict(cam_id="gone", site="pilot-gone", huc4="0020", level_change=None)
    split = make_split(cams + [unusable], PILOT | {"pilot-gone"})
    assert not {"cam57", "cam58", "cam59"} & set(split["final"])
    assert all("gone" not in split[group] for group in GROUPS)


def test_a_pilot_basin_where_no_camera_moved_a_foot_goes_to_training():
    cams = [
        dict(cam_id="flat1", site="a", huc4="0001", level_change=0.5),
        dict(cam_id="flat2", site="b", huc4="0001", level_change=0.2),
        dict(cam_id="moving", site="c", huc4="0002", level_change=2.0),
    ]
    split = make_split(cams, {"a", "c"})
    assert split == dict(train=["flat1", "flat2"], practice=["moving"], final=[], dropped=[])
