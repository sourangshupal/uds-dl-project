from fastapi.testclient import TestClient
from summarizer.inference import api

class FakePredictor:
    def __init__(self, *args): pass
    def summarize(self, text):
        if not text.strip() or text == "too long": raise api.InvalidInput("invalid input")
        return {"summary": "A summary", "input_tokens": 3, "chunk_count": 1, "generation_seconds": 0.01}


def test_api(monkeypatch):
    monkeypatch.setattr(api, "Summarizer", FakePredictor)
    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/summarize", json={"text": "Some news"}).json()["summary"] == "A summary"
        assert client.post("/summarize", json={"text": " "}).status_code == 422
        assert client.post("/summarize", json={"text": "too long"}).status_code == 422
