"""The page in a real browser (this PC's Edge), on made-up pairs."""

import http.server
import json
import shutil
import threading
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from test_site import FAILURE, RESULT, SPLIT, script

from browser import LAPTOP, PHONE, edge

SITE = Path(__file__).resolve().parents[1] / "site"
HEADERS = dict(line.strip().split(": ", 1) for line in (SITE / "_headers").read_text(encoding="utf-8").splitlines()[1:])


def made_up(count=12):
    """Pairs whose gauge answer is A for even numbers. The model is right except on every third."""
    pairs = []
    for n in range(count):
        higher = "AB"[n % 2]
        wrong = n % 3 == 2
        pairs.append(dict(id=f"pair{n}", river=f"Clear River at Town {n}", state="Wisconsin", days_apart=n + 1,
                          date_a="2026-03-01", date_b="2026-03-09", higher=higher, gap_ft=round(1.2 + 1.7 * n, 2),
                          model="BA"[n % 2] if wrong else higher, confidence=0.55 if wrong else 0.93, sure=not wrong,
                          steven=higher))
    return dict(opening="pair5", played=count, removed={}, steven=dict(right=count, wrong=0, unsure=0),
                model=dict(right=8, wrong=4, right_where_i_answered=8), pairs=pairs)


def photo(path, words, color, size=(720, 405)):
    image = Image.new("RGB", size, color)
    ImageDraw.Draw(image).text((20, 20), words, fill="white")
    image.save(path, "WEBP", quality=60)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    site = tmp_path_factory.mktemp("page") / "site"
    shutil.copytree(SITE, site, ignore=shutil.ignore_patterns("photos", "data", "index.html"))
    (site / "photos").mkdir()
    (site / "data").mkdir()
    game = made_up()
    for pair in game["pairs"]:
        for side in "ab":
            photo(site / "photos" / f"{pair['id']}-{side}.webp", f"{pair['id']} {side} covered", (60, 90, 80))
            photo(site / "photos" / f"{pair['id']}-{side}-original.webp", f"{pair['id']} {side}", (110, 90, 60))
    for side in "ab":
        photo(site / "photos" / f"fail-1-{side}.webp", f"fail {side}", (80, 60, 90))
    (site / "data" / "game.json").write_text(json.dumps(game), encoding="utf-8")
    (site / "index.html").write_text(script.build(RESULT, SPLIT, game, [FAILURE]), encoding="utf-8")
    return site


@pytest.fixture
def service():
    """What the counter answers, and the guesses it was sent."""
    Service.guesses = []
    yield Service
    Service.totals, Service.guesses, Service.broken = {}, [], False


class Service:
    totals, guesses, broken = {}, [], False
    record = dict(began="2026-12-30", day="2026-12-30", days=1, cameras=90, pairs=2300, model=0.7, season=0.52, lost=0,
                  today={}, missing={"no photo": 6})


@pytest.fixture(scope="module")
def address(folder):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args):
            super().__init__(*args, directory=str(folder))

        def log_message(self, *args):
            pass

        def end_headers(self):
            for name, value in HEADERS.items():
                self.send_header(name, value)
            super().end_headers()

        def reply(self, status, body=b""):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            super().end_headers()
            self.wfile.write(body)

        def do_GET(self):
            answers = {"/api/totals": Service.totals, "/api/record": Service.record}
            if self.path not in answers:
                return super().do_GET()
            self.reply(503) if Service.broken else self.reply(200, json.dumps(answers[self.path]).encode())

        def do_POST(self):
            Service.guesses.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.reply(503 if Service.broken else 204)

        def handle(self):
            try:
                super().handle()
            except ConnectionError:  # the browser hung up
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module")
def browser():
    with edge() as found:
        yield found


@pytest.fixture
def open_page(browser, address):
    """Opens the page. Afterward, nothing may have gone wrong or been asked of another address."""
    contexts, problems = [], []

    def opener(view=LAPTOP, expect=(), before=lambda page: None):
        context = browser.new_context(**view)
        context.set_default_timeout(8000)
        contexts.append(context)
        page = context.new_page()
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.on("console", lambda message: message.type == "error" and not any(
            word in message.text for word in expect) and problems.append(message.text))
        page.on("request", lambda request: request.url.startswith((address, "data:", "blob:")) or
                problems.append(f"asked {request.url}"))
        before(page)
        page.goto(address, wait_until="domcontentloaded")  # a held photo would hold back "load" too
        return page

    yield opener
    for context in contexts:
        context.close()
    assert problems == []


def ready(page):
    page.locator("#a:enabled").wait_for()  # the page's security rule forbids Playwright's wait_for_function


def click(page, selector):
    """A click by someone who isn't double clicking: the page ignores one right after another."""
    since = time.monotonic() - clicked.get(page, 0)
    page.wait_for_timeout(max(0, 450 - 1000 * since))
    page.click(selector)
    clicked[page] = time.monotonic()


clicked = {}


def pair_on(page):
    """The number of the pair on the screen, from its photo's address."""
    return int(page.locator("#photo-a").get_attribute("src").split("pair")[1].split("-")[0])


def test_the_first_pair_is_the_opening_one_and_gives_nothing_away(open_page):
    page = open_page()
    ready(page)
    assert pair_on(page) == 5
    assert "original" not in page.locator("#photo-a").get_attribute("src")
    assert "6 days apart" in page.locator("#place").text_content()
    game = page.locator("#game").inner_text()
    assert not any(word in game for word in ("Clear River", "2026", "March", "feet", "Right", "The model said"))
    assert page.locator("#gauge text").count() == 0  # no numbers yet


def test_the_original_photos_and_dates_appear_only_after_the_guess(open_page):
    page = open_page()
    ready(page)
    click(page, "#b")
    page.locator("#photo-b[src*=original]").wait_for()
    told = page.locator("#told").inner_text()
    assert "Clear River at Town 5, Wisconsin" in told and "March 1, 2026" in told and "March 9, 2026" in told
    assert page.locator("#photo-a").get_attribute("alt") == "Photo A, March 1, 2026"


def test_right_and_wrong_have_a_sign_and_a_word(open_page):
    page = open_page()
    ready(page)
    click(page, "#b")  # right, and the model is wrong on this one
    assert page.locator("#verdict").inner_text() == "✓ Right. B was higher, by 9.7 feet."
    assert page.locator("#model").inner_text() == "The model said A. ✗ Wrong, and it was unsure (55%)."
    assert page.locator("#tally-you td").first.text_content() == "✓right"
    assert page.locator("#tally-model td").first.text_content() == "✗wrong"
    click(page, "#next")
    ready(page)
    other = "a" if pair_on(page) % 2 else "b"
    click(page, f"#{other}")
    assert page.locator("#verdict").inner_text().startswith("✗ No. ")
    click(page, "#next")
    ready(page)
    click(page, "#cannot")
    assert page.locator("#verdict").inner_text().endswith("feet.")
    assert page.locator("#tally-you td").nth(2).text_content() == "?can't tell"


def test_the_visitors_own_choice_stays_marked(open_page):
    page = open_page()
    ready(page)
    assert page.locator("[aria-pressed=true]").count() == 0
    click(page, "#cannot")
    assert page.locator("[aria-pressed=true]").get_attribute("id") == "cannot"
    click(page, "#next")
    ready(page)
    assert page.locator("[aria-pressed=true]").count() == 0


def test_the_result_stands_below_the_photos_until_the_guess(open_page):
    page = open_page()
    ready(page)
    assert "74 of 100" in page.locator("#before-guess").inner_text()
    click(page, "#a")
    assert not page.locator("#before-guess").is_visible()


def test_no_letter_covers_a_number_on_a_phone(open_page):
    page = open_page(PHONE)
    ready(page)
    for _ in range(10):
        click(page, "#a")
        page.wait_for_timeout(30)
        tabs = [tab.bounding_box() for tab in page.locator("#gauge .tab").all()]
        for number in page.locator("#gauge .foot").all():
            box = number.bounding_box()
            for tab in tabs:
                assert (box["x"] + box["width"] <= tab["x"] or box["y"] + box["height"] * .8 <= tab["y"]
                        or tab["y"] + tab["height"] <= box["y"] + box["height"] * .2)
        click(page, "#next")
        if page.locator("#end").is_visible():
            break
        ready(page)


def test_the_gauge_shows_the_gap(open_page):
    page = open_page()
    ready(page)
    click(page, "#b")
    page.wait_for_timeout(1200)  # the water has risen
    letters = {tab.text_content(): tab.bounding_box()["y"] for tab in page.locator("#gauge .letter").all()}
    assert letters["B"] < letters["A"]  # higher up
    assert [number.text_content() for number in page.locator("#gauge .foot").all()] == ["5", "10"]


def test_buttons_wait_for_both_photos(open_page):
    held = []
    page = open_page(before=lambda page: page.route("**/pair5-b.webp", lambda route: held.append(route)))
    page.wait_for_timeout(500)
    assert page.locator("#a").is_disabled() and page.locator("#cannot").is_disabled()
    page.keyboard.press("a")
    assert not page.locator("#told").is_visible()
    held[0].continue_()
    ready(page)
    page.keyboard.press("a")
    assert page.locator("#told").is_visible()


def test_photos_that_dont_load_can_be_asked_for_again(open_page):
    failing = [True]

    def answer(route):
        route.abort() if failing[0] else route.continue_()

    page = open_page(expect=("Failed to load",), before=lambda page: page.route("**/pair5-a.webp", answer))
    page.locator("#trouble").wait_for()
    assert page.locator("#a").is_disabled()
    failing[0] = False
    click(page, "#again")
    ready(page)
    assert not page.locator("#trouble").is_visible()


def test_a_double_tap_counts_once(open_page):
    page = open_page()
    ready(page)
    page.dblclick("#b")
    page.wait_for_timeout(100)
    assert page.locator("#verdict").inner_text().startswith("✓ Right")
    page.keyboard.press("a")
    assert page.locator("#tally-you td").first.text_content() == "✓right"
    page.wait_for_timeout(450)
    page.dblclick("#next")
    ready(page)
    assert page.locator("#tally-you td .sign").count() == 1  # the second pair has no guess yet


@pytest.mark.parametrize("width, height", [(844, 390), (360, 640), (375, 553)])
def test_a_double_tap_on_a_phone_does_one_thing(open_page, service, width, height):
    """After a tap the page scrolls, and another button may lie under the finger."""
    page = open_page(PHONE | dict(viewport=dict(width=width, height=height)))

    def twice(selector):
        page.locator(selector).scroll_into_view_if_needed()
        box = page.locator(selector).bounding_box()
        spot = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.touchscreen.tap(*spot)
        page.wait_for_timeout(150)
        page.touchscreen.tap(*spot)
        page.wait_for_timeout(500)

    for place in range(1, 6):
        ready(page)
        twice("#cannot" if place % 2 else "#a")
        assert page.locator("#told").is_visible()  # the result wasn't skipped
        assert len(service.guesses) == place
        twice("#next")
        assert not page.locator("#told").is_visible()  # the next pair wasn't guessed


def test_a_finished_round_isnt_waiting_after_a_reload(open_page):
    page = open_page()
    for _ in range(10):
        ready(page)
        page.keyboard.press("a")
        page.keyboard.press("Enter")
    page.locator("#end").wait_for()
    page.reload()
    ready(page)
    assert not page.locator("#end").is_visible()
    assert page.locator("#tally-you td .sign").count() == 0


def test_the_old_answer_leaves_the_gauge_before_the_next_photos_come(open_page):
    held = []
    page = open_page()
    ready(page)
    page.route("**/*-b.webp", lambda route: held.append(route))
    page.keyboard.press("a")
    assert page.locator("#gauge .letter").count() == 2
    page.keyboard.press("Enter")
    page.wait_for_timeout(200)
    assert page.locator("#a").is_disabled() and page.locator("#gauge .letter").count() == 0
    for route in held:
        route.continue_()


def test_the_letters_do_nothing_while_reading_further_down(open_page):
    page = open_page()
    ready(page)
    page.evaluate("document.getElementById('before').scrollIntoView()")
    page.keyboard.press("a")
    assert not page.locator("#told").is_visible()
    page.evaluate("scrollTo(0, 0)")
    page.keyboard.press("a")
    assert page.locator("#told").is_visible()


def test_a_reload_keeps_the_round(open_page):
    page = open_page()
    ready(page)
    click(page, "#b")
    page.reload()
    page.locator("#told").wait_for()
    assert page.locator("#verdict").inner_text().startswith("✓ Right")
    click(page, "#next")
    ready(page)
    second = pair_on(page)
    page.reload()
    ready(page)
    assert pair_on(page) == second


def test_it_plays_with_the_keyboard_to_the_end_of_a_round(open_page):
    page = open_page()
    for place in range(10):
        ready(page)
        page.keyboard.press("abc"[place % 3])
        assert page.evaluate("document.activeElement.id") == "next"
        assert page.evaluate("getComputedStyle(document.activeElement).outlineStyle") != "none"
        page.keyboard.press("Enter")
    page.locator("#end").wait_for()
    assert "of 10" in page.locator("#total").inner_text() and "The model got" in page.locator("#total").inner_text()
    click(page, "#more")
    ready(page)
    assert page.locator("#tally-you td .sign").count() == 0


def test_each_guess_is_counted_once_and_nothing_else_is_sent(open_page, service):
    page = open_page()
    ready(page)
    page.dblclick("#b")
    page.reload()
    page.locator("#told").wait_for()
    click(page, "#next")
    ready(page)
    page.keyboard.press("c")
    page.wait_for_timeout(200)
    assert service.guesses[0] == dict(pair="pair5", choice="B")
    assert [guess["choice"] for guess in service.guesses] == ["B", "?"]


def test_other_visitors_are_told_of_after_the_guess(open_page, service):
    service.totals = dict(pair5=dict(a=10, b=30, unsure=0))
    page = open_page()
    ready(page)
    assert not page.locator("#others").is_visible()
    click(page, "#b")
    assert page.locator("#others").inner_text() == "Of 40 guesses by visitors, 75% were right and 0% were \"can't tell\"."
    click(page, "#next")
    ready(page)
    click(page, "#b")
    assert not page.locator("#others").is_visible()  # nobody has played this one yet


def test_the_live_record_is_told(open_page, service):
    page = open_page()
    page.locator("#live").wait_for()
    assert "As an average over the cameras, the model puts 70 of 100 in the right order." in page.locator("#live").inner_text()
    assert "6 had no photo" in page.locator("#live-day").inner_text()


def test_without_a_record_the_section_stays_away(open_page, service):
    service.broken = True
    page = open_page(expect=("Failed to load",))
    ready(page)
    page.wait_for_timeout(300)
    assert not page.locator("#live").is_visible()


def test_the_game_goes_on_when_the_service_fails(open_page, service):
    service.broken = True
    page = open_page(expect=("Failed to load",))
    for _ in range(3):
        ready(page)
        click(page, "#a")
        assert page.locator("#told").is_visible() and not page.locator("#others").is_visible()
        assert not page.locator("#trouble").is_visible()
        click(page, "#next")


@pytest.mark.parametrize("width", [320, 390])
def test_it_fits_a_phone(open_page, width):
    page = open_page(PHONE | dict(viewport=dict(width=width, height=780)))
    ready(page)
    assert page.evaluate("document.documentElement.scrollWidth") <= width
    a, b, gauge = (page.locator(f"#{name}").bounding_box() for name in ("photo-a", "photo-b", "gauge"))
    assert b["y"] >= a["y"] + a["height"]  # stacked
    assert gauge["height"] >= a["height"] + b["height"]  # along both
    for name in ("a", "cannot", "b"):
        box = page.locator(f"#{name}").bounding_box()
        assert box["height"] >= 44 and box["y"] + box["height"] <= 780, name  # in sight, and big enough for a thumb
    cells = [cell.bounding_box()["width"] for cell in page.locator("#tally-you td").all()]
    assert min(cells) > 18 and max(cells) - min(cells) < 2  # as wide before a guess as after it
    click(page, "#b")
    page.locator("#told").wait_for()
    assert page.evaluate("document.documentElement.scrollWidth") <= width


def test_little_motion_for_those_who_ask(open_page):
    page = open_page(LAPTOP | dict(reduced_motion="reduce"))
    ready(page)
    click(page, "#b")
    assert page.evaluate("getComputedStyle(document.querySelector('#gauge .rise')).animationName") == "none"
