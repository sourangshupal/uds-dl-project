import pytest
from pathlib import Path

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from summarizer.inference.schemas import SummarizeResponse
from summarizer import ui_client

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_app_summarizes_article(monkeypatch):
    monkeypatch.setattr(ui_client, "api_ready", lambda url: True)
    monkeypatch.setattr(ui_client, "summarize_article", lambda url, text: SummarizeResponse(summary="A useful summary.", input_tokens=8, chunk_count=1, generation_seconds=0.5))
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    app.text_area[0].set_value("An example article.")
    app.button[0].click().run()
    assert not app.exception
    assert app.text_area[1].value == "A useful summary."
    assert app.metric[0].value == "8"


def test_app_handles_empty_and_unavailable_api(monkeypatch):
    monkeypatch.setattr(ui_client, "api_ready", lambda url: False)
    def fail(url, text):
        raise ui_client.APIError("Cannot reach the summarization API. Start the API and try again.")
    monkeypatch.setattr(ui_client, "summarize_article", fail)
    app = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert any("API unavailable" in item.value for item in app.warning)
    app.button[0].click().run()
    assert any("Paste an article" in item.value for item in app.warning)
    app.text_area[0].set_value("An example article.")
    app.button[0].click().run()
    assert any("Cannot reach" in item.value for item in app.error)
