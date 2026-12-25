import io
import json

import pytest

from summarizer.serving import deploy
from summarizer.ui import streamlit_app


class FakeRuntime:
    def __init__(self, response=None):
        self.response = response
        self.captured = {}

    def invoke_endpoint(self, **kwargs):
        self.captured = kwargs
        return {"Body": io.BytesIO(json.dumps(self.response).encode())}


def test_invoke_summary_passthrough(monkeypatch):
    runtime = FakeRuntime(response={"summary": "s", "input_tokens": 5,
                                    "chunk_count": 1, "generation_seconds": 1.0})
    monkeypatch.setattr(deploy, "client", lambda name: runtime)
    result = streamlit_app.invoke_summary("hello", "some-endpoint", "us-east-1")
    assert result["summary"] == "s"
    assert runtime.captured["EndpointName"] == "some-endpoint"
    assert json.loads(runtime.captured["Body"])["text"] == "hello"


def test_friendly_error_stopped_endpoint():
    msg = streamlit_app.friendly_error(deploy.EndpointStoppedError("nope"))
    assert "summarizer-endpoint start" in msg


def test_friendly_error_validation():
    assert "100,000" in streamlit_app.friendly_error(ValueError("over 100,000"))


def test_friendly_error_unknown():
    assert "Summarization failed" in streamlit_app.friendly_error(RuntimeError("boom"))


def test_ui_config_defaults(monkeypatch):
    monkeypatch.delenv("SAGEMAKER_ENDPOINT_NAME", raising=False)
    endpoint, region = streamlit_app.ui_config()
    assert endpoint == deploy.ENDPOINT_NAME
    assert region == deploy.REGION


def test_ui_config_empty_env_raises(monkeypatch):
    monkeypatch.setenv("SAGEMAKER_ENDPOINT_NAME", "")
    with pytest.raises(streamlit_app.UIConfigError):
        streamlit_app.ui_config()


def test_invoke_summary_rejects_oversized_text(monkeypatch):
    def _boom(name):
        raise AssertionError("client must not be created for oversized input")
    monkeypatch.setattr(deploy, "client", _boom)
    with pytest.raises(ValueError, match="100,000"):
        streamlit_app.invoke_summary("a" * 100_001, "endpoint", "us-east-1")
