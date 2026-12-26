"""The checksums that hold the split, the scoring code and the rules still."""

import hashlib

import pytest

from unseen_river import lock


@pytest.fixture
def root(tmp_path):
    for name in lock.LOCKED:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(f"{name}\nsecond line\n".encode())
    return tmp_path


def test_the_split_the_rules_and_the_scoring_code_are_locked():
    assert sorted(lock.LOCKED) == [
        "rules/RULES.md", "rules/split.json", "src/unseen_river/score.py", "src/unseen_river/verdict.py"]


def test_lock_holds_sha256_of_each_file(root):
    lock.write(root)
    lines = (root / "rules" / "LOCK.txt").read_bytes().decode().split("\n")
    digest = hashlib.sha256(b"rules/RULES.md\nsecond line\n").hexdigest()
    assert f"{digest}  rules/RULES.md" in lines
    assert len(lines) == 5 and lines[-1] == ""
    lock.check(root)


def test_line_endings_do_not_change_a_checksum(root):
    lock.write(root)
    for name in lock.LOCKED:
        (root / name).write_bytes((root / name).read_bytes().replace(b"\n", b"\r\n"))
    lock.check(root)


@pytest.mark.parametrize("name", lock.LOCKED)
def test_a_changed_or_missing_file_breaks_the_lock(root, name):
    lock.write(root)
    (root / name).write_bytes(b"changed\n")
    with pytest.raises(lock.LockBroken, match=name):
        lock.check(root)
    (root / name).unlink()
    with pytest.raises(lock.LockBroken, match=name):
        lock.check(root)


def test_a_missing_or_shortened_lock_is_broken(root):
    with pytest.raises(lock.LockBroken, match="LOCK.txt"):
        lock.check(root)
    lock.write(root)
    path = root / "rules" / "LOCK.txt"
    path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
    with pytest.raises(lock.LockBroken):
        lock.check(root)


def test_a_lock_is_never_written_over(root):
    lock.write(root)
    before = (root / "rules" / "LOCK.txt").read_bytes()
    (root / "rules" / "RULES.md").write_bytes(b"easier rules\n")
    with pytest.raises(FileExistsError):
        lock.write(root)
    assert (root / "rules" / "LOCK.txt").read_bytes() == before


def test_every_file_must_exist_to_lock(root):
    (root / "rules" / "split.json").unlink()
    with pytest.raises(FileNotFoundError):
        lock.write(root)
    assert not (root / "rules" / "LOCK.txt").exists()


@pytest.mark.parametrize("garbled", [b"no-two-spaces", b"", b"\xff\xfe"])
def test_a_garbled_line_breaks_the_lock(root, garbled):
    lock.write(root)
    path = root / "rules" / "LOCK.txt"
    path.write_bytes(path.read_bytes() + garbled + b"\n")
    with pytest.raises(lock.LockBroken, match="LOCK.txt"):
        lock.check(root)
