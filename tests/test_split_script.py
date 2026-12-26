"""The split step: what it writes and when it refuses to."""

import importlib.util
import json
from pathlib import Path

import pytest

from unseen_river import store

SPEC = importlib.util.spec_from_file_location("splitting", Path(__file__).parents[1] / "scripts" / "03_split.py")
splitting = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(splitting)


class FakeClient:
    """Stands in for usgs.Client. `basins` maps site to basin code."""

    def __init__(self, basins=None, neighbor=None):
        self.basins = basins or {}
        self.neighbor = neighbor
        self.asked = []

    def locations(self, sites):
        self.asked += sites
        return {s: dict(site_type="ST", huc=self.basins[s]) for s in sites if s in self.basins}

    def nearest_basin(self, lat, lon):
        return self.neighbor


def set_up(tmp_path, cameras=400, pilot_basins=75, pilot=None):
    """Steps 1 and 2 finished: four cameras a basin, the first pilot_basins with a pilot site."""
    data, rules = tmp_path / "data", tmp_path / "rules"
    catalog, records = [], []
    for n in range(cameras):
        cam, site = f"cam{n:03}", f"site{n:03}"
        catalog.append(dict(camId=cam, nwisId=site, createdDate="2024-01-01", hideCam=False,
                            newestImageDT="2026-12-20", lat="40.0", lng="-75.0"))
        records.append(dict(site=site, cam_id=cam, huc=f"{n // 4:04}0101", lat=40.0, lon=-75.0,
                            state="NY", tidal=False))
        store.write_json(data / "samples" / f"{cam}.json", dict(
            cam_id=cam, site=site, samples=[dict(level=4.3), dict(level=5.3)], extremes=[dict(level=50.0)]))
    store.write_json(data / "cameras.json", catalog)
    store.write_json(data / "sites.json", records)
    if pilot is None:
        pilot = {f"site{b * 4:03}": f"cam{b * 4:03}" for b in range(pilot_basins)}
    store.write_json(rules / "pilot_sites.json", pilot)
    store.write_json(rules / "seen_sites.json", {})
    return data, rules


def test_writes_the_four_groups_and_each_camera(tmp_path, capsys):
    data, rules = set_up(tmp_path)
    splitting.run(FakeClient(), data, rules)
    split = json.loads((rules / "split.json").read_bytes())
    assert set(split) == {"train", "practice", "final", "dropped", "left_out", "cameras",
                          "looked_up_basins", "refused_sites"}
    assert split["left_out"] == [] and split["looked_up_basins"] == {} and split["refused_sites"] == {}
    assert [len(split[g]) for g in ("train", "practice", "final", "dropped")] == [232, 68, 100, 0]
    assert split["cameras"]["cam005"] == dict(site="site005", huc4="0001", state="NY", level_change=1.0)
    assert len(split["cameras"]) == 400
    out = capsys.readouterr().out
    for line in ("train: 232 cameras in 58 basins", "practice: 68 cameras in 17 basins",
                 "final: 100 cameras in 25 basins", "dropped: 0 cameras in 0 basins"):
        assert line in out.splitlines()


def test_the_same_data_gives_the_same_bytes(tmp_path):
    data, rules = set_up(tmp_path)
    splitting.run(FakeClient(), data, rules)
    first = (rules / "split.json").read_bytes()
    records = json.loads((data / "sites.json").read_bytes())
    store.write_json(data / "sites.json", records[::-1])
    splitting.run(FakeClient(), data, rules)
    assert (rules / "split.json").read_bytes() == first


@pytest.mark.parametrize("cameras, pilot_basins, message", [
    (400, 81, "final has 76 cameras, fewer than 80"),
    (320, 60, "train has 172 cameras, fewer than 180"),
])
def test_stops_when_a_group_is_too_small(tmp_path, capsys, cameras, pilot_basins, message):
    data, rules = set_up(tmp_path, cameras, pilot_basins)
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules)
    assert message in str(stop.value.code)
    assert not (rules / "split.json").exists()
    assert "final: " in capsys.readouterr().out


def test_refuses_once_the_rules_are_locked(tmp_path):
    data, rules = set_up(tmp_path)
    (rules / "split.json").write_bytes(b"locked split")
    (rules / "LOCK.txt").write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules)
    assert "LOCK.txt" in str(stop.value.code)
    assert (rules / "split.json").read_bytes() == b"locked split"


def test_an_unusable_camera_is_left_out_but_still_marks_a_pilot_basin(tmp_path):
    data, rules = set_up(tmp_path)
    (data / "samples" / "cam300.json").unlink()
    store.write_json(data / "unusable.json", {"cam300": "few photos"})
    pilot = json.loads((rules / "pilot_sites.json").read_bytes()) | {"site300": "cam300"}
    store.write_json(rules / "pilot_sites.json", pilot)
    client = FakeClient()
    splitting.run(client, data, rules)
    split = json.loads((rules / "split.json").read_bytes())
    assert "cam300" not in split["cameras"]
    assert not {"cam301", "cam302", "cam303"} & set(split["final"])
    assert client.asked == []


@pytest.mark.parametrize("client", [
    FakeClient({"elsewhere": "00990101"}),
    FakeClient(neighbor=("00000001", "00990101")),
])
def test_a_pilot_site_with_no_record_is_looked_up(tmp_path, capsys, client):
    """A pilot site step 1 skipped still keeps its basin out of the final test."""
    data, rules = set_up(tmp_path)
    catalog = json.loads((data / "cameras.json").read_bytes())
    catalog.append(dict(camId="old", nwisId="elsewhere", createdDate="2024-01-01", hideCam=True,
                        newestImageDT=None, lat="40.0", lng="-75.0"))
    store.write_json(data / "cameras.json", catalog)
    pilot = json.loads((rules / "pilot_sites.json").read_bytes()) | {"elsewhere": "old"}
    store.write_json(rules / "pilot_sites.json", pilot)
    splitting.run(client, data, rules)
    split = json.loads((rules / "split.json").read_bytes())
    assert client.asked == ["elsewhere"]
    assert split["looked_up_basins"] == {"elsewhere": "0099"}
    assert "looked up the basin of pilot site elsewhere: 0099" in capsys.readouterr().out.splitlines()
    assert not [c for c in split["final"] if split["cameras"][c]["huc4"] == "0099"]
    assert len(split["final"]) == 96


def test_stops_if_a_pilot_basin_cannot_be_found(tmp_path):
    data, rules = set_up(tmp_path, pilot={"nowhere": "old"})
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules)
    assert "nowhere" in str(stop.value.code)
    assert not (rules / "split.json").exists()


def test_stops_while_photos_are_still_to_be_chosen(tmp_path):
    data, rules = set_up(tmp_path)
    (data / "samples" / "cam007.json").unlink()
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules)
    assert "02_choose_photos.py" in str(stop.value.code)
    assert not (rules / "split.json").exists()


def test_stops_while_gauges_are_still_to_be_collected(tmp_path, capsys):
    data, rules = set_up(tmp_path)
    records = json.loads((data / "sites.json").read_bytes())
    store.write_json(data / "sites.json", records[:-1])
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules)
    assert "01_gauges.py" in str(stop.value.code)
    # A site the service refuses to answer for doesn't hold up the split.
    store.write_json(data / "failed.json", {"site399": dict(cam_id="cam399", reason="404")})
    splitting.run(FakeClient(), data, rules)
    assert "1 sites the service refused to answer for are left out" in capsys.readouterr().out
    assert json.loads((rules / "split.json").read_bytes())["refused_sites"] == {"site399": "404"}


def no_photo_list(data, *numbers, refused=True):
    """Cameras with gauge readings whose photo list step 2 never got."""
    if refused:
        failed = store.read_json(data / "photo_failed.json", {})
        store.write_json(data / "photo_failed.json", failed | {f"cam{n:03}": "404" for n in numbers})
    for n in numbers:
        (data / "samples" / f"cam{n:03}.json").unlink()
        (data / "gauges").mkdir(exist_ok=True)
        (data / "gauges" / f"site{n:03}.npz").write_bytes(b"")


def test_cameras_can_be_left_out_by_name(tmp_path, capsys):
    data, rules = set_up(tmp_path)
    no_photo_list(data, 301, 7)
    splitting.run(FakeClient(), data, rules, leave_out=["cam301", "cam007", "cam301"])
    split = json.loads((rules / "split.json").read_bytes())
    assert split["left_out"] == ["cam007", "cam301"]
    listed = [c for g in ("train", "practice", "final", "dropped") for c in split[g]]
    assert len(listed) == 398 == len(split["cameras"])
    assert not {"cam007", "cam301"} & (set(listed) | set(split["cameras"]))
    assert "left out: cam007, cam301" in capsys.readouterr().out.splitlines()


def test_a_left_out_pilot_camera_still_keeps_its_basin_out_of_the_final_test(tmp_path):
    data, rules = set_up(tmp_path)
    pilot = json.loads((rules / "pilot_sites.json").read_bytes()) | {"site300": "cam300"}
    store.write_json(rules / "pilot_sites.json", pilot)
    no_photo_list(data, 300)
    splitting.run(FakeClient(), data, rules, leave_out=["cam300"])
    split = json.loads((rules / "split.json").read_bytes())
    assert not {"cam301", "cam302", "cam303"} & set(split["final"])


def test_leaving_one_camera_out_does_not_excuse_another(tmp_path):
    data, rules = set_up(tmp_path)
    no_photo_list(data, 7, 8)
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules, leave_out=["cam007"])
    assert "1 cameras have no photos chosen" in str(stop.value.code)
    assert not (rules / "split.json").exists()


def test_a_camera_without_a_recorded_refusal_cannot_be_left_out(tmp_path):
    data, rules = set_up(tmp_path)
    no_photo_list(data, 7, refused=False)
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules, leave_out=["cam007"])
    assert "cam007" in str(stop.value.code) and "photo_failed.json" in str(stop.value.code)
    assert not (rules / "split.json").exists()


@pytest.mark.parametrize("cam_id, why", [
    ("cam999", "no gauge data"),        # not a camera step 1 saved
    ("cam001", "no gauge data"),        # a record, but its readings file is gone
    ("cam002", "photos chosen"),
    ("cam003", "unusable"),
])
def test_only_a_camera_missing_its_photos_can_be_left_out(tmp_path, cam_id, why):
    data, rules = set_up(tmp_path)
    no_photo_list(data, 1, 2, 3)
    (data / "gauges" / "site001.npz").unlink()
    store.write_json(data / "samples" / "cam002.json", dict(samples=[dict(level=1.0)]))
    store.write_json(data / "unusable.json", {"cam003": "few photos"})
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules, leave_out=[cam_id])
    assert cam_id in str(stop.value.code) and why in str(stop.value.code)
    assert not (rules / "split.json").exists()


def test_the_command_line_takes_leave_out_more_than_once(monkeypatch):
    asked = []
    monkeypatch.setattr(splitting, "run", lambda client, data, rules, leave_out: asked.append(leave_out))
    for argv in (["03_split.py"], ["03_split.py", "--leave-out", "a", "--leave-out", "b"]):
        monkeypatch.setattr("sys.argv", argv)
        splitting.main()
    assert asked == [[], ["a", "b"]]


def test_a_group_too_small_removes_an_older_split(tmp_path, capsys):
    data, rules = set_up(tmp_path, 400, 81)
    (rules / "split.json").write_bytes(b"older split")
    with pytest.raises(SystemExit):
        splitting.run(FakeClient(), data, rules)
    assert not (rules / "split.json").exists()
    assert "Deleted the older" in capsys.readouterr().out


def test_a_locked_split_survives_data_that_would_be_too_small(tmp_path):
    data, rules = set_up(tmp_path, 400, 81)
    (rules / "split.json").write_bytes(b"locked split")
    (rules / "LOCK.txt").write_bytes(b"")
    with pytest.raises(SystemExit):
        splitting.run(FakeClient(), data, rules)
    assert (rules / "split.json").read_bytes() == b"locked split"


def test_a_seen_site_keeps_its_whole_basin_out_of_the_final_test(tmp_path):
    data, rules = set_up(tmp_path)
    splitting.run(FakeClient(), data, rules)
    split = json.loads((rules / "split.json").read_bytes())
    assert {"cam300", "cam301", "cam302", "cam303"} <= set(split["final"])
    store.write_json(rules / "seen_sites.json", {"site301": dict(cam_id="cam301", reason="viewed")})
    splitting.run(FakeClient(), data, rules)
    split = json.loads((rules / "split.json").read_bytes())
    assert not {"cam300", "cam301", "cam302", "cam303"} & set(split["final"])


def test_stops_without_the_list_of_seen_sites(tmp_path):
    data, rules = set_up(tmp_path)
    (rules / "seen_sites.json").unlink()
    with pytest.raises(SystemExit) as stop:
        splitting.run(FakeClient(), data, rules)
    assert "seen_sites.json" in str(stop.value.code)
    assert not (rules / "split.json").exists()


def test_the_committed_seen_sites_are_the_two_cameras_looked_at():
    seen = json.loads((Path(__file__).parents[1] / "rules" / "seen_sites.json").read_bytes())
    reason = "photos viewed while building the caption cover"
    assert seen == {
        "05289100": dict(cam_id="MN_Minnehaha_Creek_below_Grays_Bay_Dam_in_Minnetonka", reason=reason),
        "412355086421001": dict(cam_id="IN_KANKAKEE_RIVER_BELOW_USHWY_30_NEAR_HANNA", reason=reason)}
