"""scripts/09_pick_pairs.py on a made-up project."""

import importlib.util
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from unseen_river import game_pairs, store

_SPEC = importlib.util.spec_from_file_location(
    "pick_pairs", Path(__file__).resolve().parents[1] / "scripts" / "09_pick_pairs.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Four final cameras; f3's water never moves, and one photo of f0 is bad."""
    monkeypatch.setattr(store, "ROOT", tmp_path)
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setattr(store, "SPLIT", tmp_path / "split.json")
    monkeypatch.setattr(store, "_final_unlocked", False)
    draw, cameras = random.Random(3), {}
    for n in range(4):
        cam_id, samples = f"f{n}", []
        for day in range(8):
            time = datetime(2026, 5, 1, 18) + timedelta(days=day, minutes=draw.randint(0, 20))
            samples.append(dict(time=time.isoformat(), name=f"{cam_id}___{time:%Y-%m-%dT%H-%M-%SZ}.jpg",
                                level=3.0 if n == 3 else round(draw.uniform(0, 9), 2)))
        store.write_json(tmp_path / "data" / "samples" / f"{cam_id}.json",
                         dict(cam_id=cam_id, site=cam_id, samples=samples, extremes=[]))
        cameras[cam_id] = dict(site=cam_id, huc4="0101", state="WI")
    store.write_json(tmp_path / "data" / "sites.json",
                     [dict(site=f"f{n}", lat=45.0, lon=-90.0, tidal=False) for n in range(4)])
    store.write_json(tmp_path / "split.json", dict(final=sorted(cameras), train=[], practice=[], cameras=cameras))
    (tmp_path / "results" / "final").mkdir(parents=True)
    (tmp_path / "results" / "final" / "RESULT.md").write_text("done")
    return tmp_path


def test_it_writes_the_pairs_without_any_predictions(project, capsys):
    script.main([])
    pairs = json.loads((project / "data" / "game" / "pairs.json").read_text())
    assert {pair["cam_id"] for pair in pairs} == {"f0", "f1", "f2"}
    assert set(pairs[0]) == {"pair_id", "cam_id", "name_a", "name_b", "level_a", "level_b"}
    assert "3 pairs from 3 cameras; 3 cameras had one." in capsys.readouterr().out


def test_a_bad_photo_is_never_picked(project):
    samples = json.loads((project / "data" / "samples" / "f0.json").read_text())["samples"]
    bad = {sample["name"]: "blank" for sample in samples[:7]}
    store.write_json(project / "data" / "bad_photos.json", dict(f0=bad))
    script.main([])
    assert "f0" not in (project / "data" / "game" / "pairs.json").read_text()


def test_it_waits_for_the_final_result(project):
    (project / "results" / "final" / "RESULT.md").unlink()
    with pytest.raises(SystemExit, match="final test"):
        script.main([])
    assert not (project / "data" / "game").exists()


def test_other_pairs_never_replace_the_first(project):
    script.main([])
    path = project / "data" / "game" / "pairs.json"
    script.main([])  # the same draw again is fine
    changed = json.loads(path.read_text())[1:]
    store.write_json(path, changed)
    with pytest.raises(SystemExit, match="already"):
        script.main([])
    assert json.loads(path.read_text()) == changed


def test_the_final_cameras_open_only_after_the_final_result(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path)
    monkeypatch.setattr(store, "_final_unlocked", False)
    with pytest.raises(store.FinalTestLocked, match="no result"):
        game_pairs.open_final_cameras()
    with pytest.raises(store.FinalTestLocked):
        store.check_unlocked("final")
    (tmp_path / "results" / "final").mkdir(parents=True)
    (tmp_path / "results" / "final" / "RESULT.md").write_text("done")
    game_pairs.open_final_cameras()
    store.check_unlocked("final")
