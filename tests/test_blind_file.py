"""The file Steven plays before anyone has seen the answers."""

import base64
import importlib.util
import io
import json
import re
from pathlib import Path

import pytest
from PIL import Image

_SPEC = importlib.util.spec_from_file_location(
    "blind_file", Path(__file__).resolve().parents[1] / "scripts" / "10_blind_file.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

PAIRS = [dict(pair_id=f"q{n}w8e7r6t5", cam_id=f"WI_Secret_River_{n}", level_a=12.34 + n, level_b=7.89,
              name_a=f"WI_Secret_River_{n}___2026-03-0{n + 1}T18-00-00Z.jpg",
              name_b=f"WI_Secret_River_{n}___2026-03-1{n + 1}T18-20-00Z.jpg") for n in range(3)]


def load(cam_id, name, masked):
    """A photo with hidden data in it, gray where the text is covered."""
    image = Image.new("RGB", (900, 500), (128, 128, 128) if masked else (200, 40, 40))
    exif = Image.Exif()
    exif[0x9003] = exif[0x010E] = "2026:03:01 taken at WI_Secret_River"
    saved = io.BytesIO()
    image.save(saved, "JPEG", exif=exif, comment=b"WI_Secret_River")
    return Image.open(io.BytesIO(saved.getvalue()))


@pytest.fixture(scope="module")
def page():
    return script.build(PAIRS, load)


def shown(page):
    return json.loads(re.search(r'<script type="application/json" id="pairs">(.*?)</script>', page, re.S)[1])


def test_the_file_has_no_answers(page):
    words = re.sub(r"data:image/webp;base64,[A-Za-z0-9+/=]+", "", page)
    for secret in ("Secret_River", "WI_", "12.34", "13.34", "7.89", "2026", "level", "pair_id", "model"):
        assert secret not in words, secret
    assert [set(pair) for pair in shown(page)] == [{"id", "days", "a", "b", "original_a", "original_b"}] * 3
    assert [pair["days"] for pair in shown(page)] == [10, 10, 10]


def test_the_photos_carry_no_hidden_data(page):
    for pair in shown(page):
        for key in ("a", "b", "original_a", "original_b"):
            data = base64.b64decode(pair[key].removeprefix("data:image/webp;base64,"))
            photo = Image.open(io.BytesIO(data))
            assert photo.format == "WEBP" and photo.width == 720
            assert not photo.getexif() and b"Secret" not in data and b"2026" not in data


def test_the_covered_photos_come_first_and_the_originals_stay_apart(page):
    pair = shown(page)[0]
    colors = [Image.open(io.BytesIO(base64.b64decode(pair[key].split(",")[1]))).convert("RGB").getpixel((9, 9))
              for key in ("a", "original_a")]
    assert max(colors[0]) - min(colors[0]) < 10  # gray
    assert colors[1][0] > 150 > colors[1][1]  # red


def test_the_file_works_without_internet(page):
    assert not re.search(r'(src|href)="(?!data:)', page) and "http" not in re.sub(r"base64,[A-Za-z0-9+/=]+", "", page)
    assert "import " not in script.SCRIPT.read_text(encoding="utf-8")


def test_a_file_over_50_mb_is_refused(monkeypatch):
    monkeypatch.setattr(script, "LARGEST", 1000)
    with pytest.raises(SystemExit, match="MB"):
        script.check_size("x" * 1001)
