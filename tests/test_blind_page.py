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
    context.set_default_timeout(5000)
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
    page.wait_for_timeout(500)  # both photos decoded, and the pause against double clicks over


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


@pytest.mark.parametrize("gap", [0, 200])
def test_a_double_click_answers_only_the_pair_that_was_seen(page, gap):
    wait_for(page, 1)
    page.click("#a")
    page.wait_for_timeout(gap)
    page.click("#a")
    page.wait_for_timeout(700)
    assert page.locator("#count").text_content() == "Pair 2 of 3"
    page.keyboard.press("b")
    page.wait_for_timeout(gap)
    page.keyboard.press("b")
    page.wait_for_timeout(700)
    assert page.locator("#count").text_content() == "Pair 3 of 3"


def test_the_very_last_answer_can_be_taken_back_too(page):
    for count in (1, 2, 3):
        wait_for(page, count)
        page.keyboard.press("a")
    page.locator("#part-two").wait_for()
    page.click("#undo-last")
    wait_for(page, 3)
    page.keyboard.press("b")
    page.locator("#part-two").wait_for()


def test_the_answers_can_also_be_copied(page):
    for count in (1, 2, 3):
        wait_for(page, count)
        page.keyboard.press("c")
    page.locator("#part-two").wait_for()
    assert not page.locator("#copy").is_visible()
    with page.expect_download() as download:
        page.click("#save")
    assert json.loads(page.locator("#copy").input_value()) == json.loads(download.value.path().read_text(encoding="utf-8"))
    page.locator(".row").nth(0).get_by_role("button", name="Face").click()
    assert not page.locator("#saved").is_visible()  # changed since: it has to be saved again


def test_it_fits_a_phone_too(browser, address):
    context = browser.new_context(**PHONE)
    page = context.new_page()
    page.goto(address)
    wait_for(page, 1)
    assert page.evaluate("document.documentElement.scrollWidth") <= PHONE["viewport"]["width"]
    first, second = page.locator("#photo-a").bounding_box(), page.locator("#photo-b").bounding_box()
    assert second["y"] > first["y"] + first["height"]  # stacked
    context.close()
