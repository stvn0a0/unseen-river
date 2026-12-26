"""The page where it is served to everyone. Skipped unless PAGE_AT says where that is:

    PAGE_AT=https://river.stvn0a0.dev .venv/Scripts/python.exe -m pytest tests/test_live_page.py

It makes one real guess, which is counted."""

import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from browser import PHONE, edge

AT = os.environ.get("PAGE_AT", "").rstrip("/")
SITE = Path(__file__).resolve().parents[1] / "site"
pytestmark = pytest.mark.skipif(not AT, reason="PAGE_AT is not set")


def ask(path, data=None, **headers):
    request = urllib.request.Request(f"{AT}/{path}", data=data, headers={"User-Agent": "unseen-river-research/1.0", **headers})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.status, reply.headers, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def test_every_file_arrives_as_it_is_here():
    files = [path for path in SITE.rglob("*") if path.is_file() and path.name not in ("_headers", "index.html")]
    with ThreadPoolExecutor(6) as pool:
        found = list(pool.map(lambda path: ask(path.relative_to(SITE).as_posix()), files))
    wrong = [path.name for path, (status, _, body) in zip(files, found, strict=True) if (status, body) != (200, path.read_bytes())]
    assert len(files) > 270 and wrong == []


def test_the_page_comes_with_its_rules():
    status, headers, body = ask("")
    assert status == 200 and "default-src 'self'" in headers["Content-Security-Policy"]
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert b"Which photo shows higher water?" in body


def test_what_isnt_the_page_isnt_served():
    for path in ("_headers", "worker/totals.js", "wrangler.jsonc", "rules/split.json", "data/game/pairs.json", ".git/config"):
        assert ask(path)[0] == 404, path


def test_the_counter_refuses_what_isnt_a_guess():
    pair = json.loads((SITE / "data" / "game.json").read_bytes())["opening"]
    good = json.dumps(dict(pair=pair, choice="A")).encode()
    assert ask("api/guess", good, Origin="https://example.com")[0] == 403
    assert ask("api/guess", b'{"pair":"nope","choice":"A"}', Origin=AT)[0] == 400
    assert ask("api/guess", b"x" * 300, Origin=AT)[0] == 413
    assert ask("api/guess")[0] == 405
    status, _, body = ask("api/totals")
    assert status == 200 and isinstance(json.loads(body), dict)


def test_a_round_can_be_played_on_a_phone():
    with edge() as browser:
        page = browser.new_context(**PHONE).new_page()
        sent, problems = [], []
        page.on("pageerror", lambda error: problems.append(str(error)))
        page.on("response", lambda reply: reply.url.endswith("/api/guess") and sent.append(reply.status))
        page.goto(AT, wait_until="domcontentloaded")
        page.locator("#a:enabled").wait_for()
        assert page.evaluate("document.documentElement.scrollWidth") <= PHONE["viewport"]["width"]
        page.tap("#a")
        page.locator("#told").wait_for()
        page.locator("#photo-a[src*=original]").wait_for()
        page.wait_for_timeout(1500)
        assert sent == [204] and problems == []
