"""Shared paths and files, the camera records and the final-test guard."""

from unseen_river import store


def test_json_is_written_whole_and_read_back(tmp_path):
    path = tmp_path / "new" / "a.json"
    assert store.read_json(path, []) == []
    store.write_json(path, {"b": 1, "a": [2]})
    assert store.read_json(path, None) == {"a": [2], "b": 1}
    assert path.read_bytes() == b'{\n "a": [\n  2\n ],\n "b": 1\n}'
    assert [p.name for p in path.parent.iterdir()] == ["a.json"]
