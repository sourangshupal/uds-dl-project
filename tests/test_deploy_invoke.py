import io
import json

import pytest
from botocore.exceptions import ClientError

from summarizer.serving import deploy


class FakeRuntime:
    """Mimics the real TorchServe response: output_fn's (body, content_type) tuple
    arrives as a two-element JSON list whose first element is the JSON string."""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.captured_endpoint = None
        self.captured_body = None

    def invoke_endpoint(self, EndpointName, ContentType, Body):
        self.captured_endpoint = EndpointName
        self.captured_body = Body
        if self.error is not None:
            raise self.error
        payload = [json.dumps(self.response), "application/json"]
        return {"Body": io.BytesIO(json.dumps(payload).encode())}


def test_invoke_returns_parsed_summary():
    runtime = FakeRuntime(response={"summary": "s", "input_tokens": 5,
                                    "chunk_count": 1, "generation_seconds": 1.0})
    assert deploy.invoke(runtime, "hello")["summary"] == "s"
    assert runtime.captured_endpoint == deploy.ENDPOINT_NAME
    assert json.loads(runtime.captured_body)["text"] == "hello"


def test_invoke_maps_missing_endpoint_to_stopped_error():
    runtime = FakeRuntime(error=ClientError(
        {"Error": {"Code": "ValidationError",
                   "Message": "Endpoint udssummarizer not found"}},
        "InvokeEndpoint"))
    with pytest.raises(deploy.EndpointStoppedError):
        deploy.invoke(runtime, "hello")


def test_invoke_maps_validation_exception_to_stopped_error():
    runtime = FakeRuntime(error=ClientError(
        {"Error": {"Code": "ValidationException",
                   "Message": "Could not find endpoint udssummarizer"}},
        "InvokeEndpoint"))
    with pytest.raises(deploy.EndpointStoppedError):
        deploy.invoke(runtime, "hello")


def test_invoke_rejects_oversized_text():
    runtime = FakeRuntime(response={})
    with pytest.raises(ValueError, match="100,000"):
        deploy.invoke(runtime, "a" * 100_001)


def test_runtime_client_uses_long_read_timeout():
    runtime = deploy.client("sagemaker-runtime")
    assert runtime.meta.config.read_timeout == 600
