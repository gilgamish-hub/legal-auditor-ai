"""The app renders end to end: sample contract in, reader and findings out.

This runs the real model, so it is the slowest test by far. Skip it with
`pytest -m "not slow"` or when no trained model is reachable.
"""

import pathlib

import pytest

pytest.importorskip("streamlit.testing.v1")

from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.slow

# Absolute: from Streamlit 1.65 a relative path is resolved against this test
# file rather than the working directory
APP = str(pathlib.Path(__file__).resolve().parent.parent / "src" / "app.py")
TIMEOUT = 600


@pytest.fixture(scope="module")
def analysed():
    """The app after pressing 'Analyse document' on the sample contract."""
    app = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert not app.exception

    # The first button is the sidebar's "Analyse document"
    app.button[0].click().run()
    assert not app.exception

    return app


def test_landing_page_renders_without_analysing():
    app = AppTest.from_file(APP, default_timeout=TIMEOUT).run()

    assert not app.exception

    # It explains the finding and waits, rather than classifying anything
    text = " ".join(m.value for m in app.markdown)
    assert "which clause types should be here and are not" in text
    assert "Expected clause coverage" not in text


def test_summary_and_tabs_render(analysed):
    text = " ".join(m.value for m in analysed.markdown)

    assert "Expected clause coverage" in text
    assert "risk" in text.lower()
    assert len(analysed.tabs) == 3


def test_reader_lists_clauses_and_findings(analysed):
    # One button per visible clause, plus the sidebar's analyse button
    assert len(analysed.button) > 5

    # The clause table holds a row per clause
    assert analysed.dataframe
    assert len(analysed.dataframe[-1].value) > 10


def test_downloads_are_offered(analysed):
    labels = {d.label for d in analysed.get("download_button")}

    assert labels == {"Report (PDF)", "Clauses (CSV)"}


def test_opening_a_clause_shows_its_explanation(analysed):
    app = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    app.button[0].click().run()

    # Clause buttons follow the sidebar's analyse button
    app.button[1].click().run()
    assert not app.exception

    text = " ".join(m.value for m in app.markdown)
    assert "three best guesses" in text
