"""The blind file in a real browser, opened from the disk as I will open it."""

import json

import pytest
from test_blind_file import PAIRS, load, script

from browser import LAPTOP, PHONE, edge


@pytest.fixture(scope="module")
def browser():
    with edge() as found:
        yield found


@pytest.fixture(scope="module")
def address(tmp_path_factory):
    path = tmp_path_factory.mktemp("blind") / "play-the-pairs.html"
    path.write_text(script.build(PAIRS, load), encoding="utf-8")
    return path.as_uri()


@pytest.fixture
def page(browser, address):
    context = browser.new_context(**LAPTOP)
    page = context.new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda message: message.type == "error" and problems.append(message.text))
    page.goto(address)
    yield page
    context.close()
    assert problems == []


def wait_for(page, count):
    page.wait_for_function("n => document.getElementById('count').textContent.startsWith(`Pair ${n} `) "
                           "&& document.getElementById('photo-b').complete", arg=count)
    page.wait_for_timeout(100)  # both photos decoded


def test_playing_all_and_saving(page):
    assert not page.locator("#part-two").is_visible()
    wait_for(page, 1)
    page.keyboard.press("a")
    wait_for(page, 2)
    page.click("#cannot")
    wait_for(page, 3)
    page.reload()
    wait_for(page, 3)  # kept
    page.keyboard.press("z")
    wait_for(page, 2)
    page.keyboard.press("c")
    wait_for(page, 3)
    page.click("#photo-b")
    page.locator("#part-two").wait_for()
    assert not page.locator("#part-one").is_visible()
    page.locator(".row").nth(1).get_by_role("button", name="Face").click()
    assert page.locator("#gone").text_content() == "1 pair marked for removal"
    with page.expect_download() as download:
        page.click("#save")
    assert download.value.suggested_filename == "river-answers.json"
    ids = [pair["pair_id"] for pair in PAIRS]
    assert json.loads(download.value.path().read_text(encoding="utf-8")) == dict(
        answers=dict(zip(ids, ("A", "?", "B"), strict=True)), remove={ids[1]: "face"})


def test_it_fits_a_phone_too(browser, address):
    context = browser.new_context(**PHONE)
    page = context.new_page()
    page.goto(address)
    wait_for(page, 1)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    first, second = page.locator("#photo-a").bounding_box(), page.locator("#photo-b").bounding_box()
    assert second["y"] > first["y"] + first["height"]  # stacked
    context.close()
