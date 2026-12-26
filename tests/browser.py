"""A real browser for the page tests: this PC's Edge."""

import contextlib

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
LAPTOP = dict(viewport=dict(width=1280, height=800))
PHONE = dict(viewport=dict(width=390, height=780), is_mobile=True, has_touch=True)


@contextlib.contextmanager
def edge():
    with sync_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="msedge")
        except sync_api.Error as error:
            pytest.skip(f"no Edge here: {str(error).splitlines()[0]}")
        yield browser
        browser.close()
