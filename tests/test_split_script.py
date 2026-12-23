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
    return data, rules


def test_writes_the_four_groups_and_each_camera(tmp_path, capsys):
    data, rules = set_up(tmp_path)
    splitting.run(FakeClient(), data, rules)
    split = json.loads((rules / "split.json").read_bytes())
    assert set(split) == {"train", "practice", "final", "dropped", "cameras"}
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
def test_a_pilot_site_with_no_record_is_looked_up(tmp_path, client):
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
