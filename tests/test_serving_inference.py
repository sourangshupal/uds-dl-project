import json

import pytest

from summarizer.serving import inference


def test_input_fn_accepts_valid_json():
    body = json.dumps({"text": "hello"}).encode()
    assert inference.input_fn(body, "application/json") == "hello"


def test_input_fn_rejects_oversized_text():
    body = json.dumps({"text": "a" * 100_001}).encode()
    with pytest.raises(ValueError, match="100,000"):
        inference.input_fn(body, "application/json")


def test_input_fn_rejects_bad_content_type():
    with pytest.raises(ValueError, match="application/json"):
        inference.input_fn(b"x", "text/plain")


def test_model_fn_uses_model_dir_when_config_present(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    fake = object()
    monkeypatch.setattr(inference, "Summarizer", lambda path: fake)
    assert inference.model_fn(str(tmp_path)) is fake


def test_model_fn_falls_back_one_level_down(tmp_path, monkeypatch):
    nested = tmp_path / "checkpoint-125"
    nested.mkdir()
    (nested / "config.json").write_text("{}")
    fake = object()
    seen = []
    monkeypatch.setattr(inference, "Summarizer", lambda path: seen.append(path) or fake)
    assert inference.model_fn(str(tmp_path)) is fake
    assert seen == [str(nested)]


def test_model_fn_raises_when_no_config(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "Summarizer", lambda path: object())
    with pytest.raises(FileNotFoundError):
        inference.model_fn(str(tmp_path))


def test_output_fn_serializes_prediction():
    body, ctype = inference.output_fn({"summary": "s", "input_tokens": 1,
                                       "chunk_count": 1, "generation_seconds": 0.1},
                                      "application/json")
    assert ctype == "application/json"
    assert json.loads(body)["summary"] == "s"


def test_flat_predictor_import_fallback(monkeypatch):
    import importlib
    import sys
    import types

    # Simulate the flat sourcedir layout inside the SageMaker container:
    # package import fails, a sibling predictor.py provides Summarizer.
    monkeypatch.setitem(sys.modules, "summarizer.inference.predictor", None)
    stub = types.ModuleType("predictor")
    stub.Summarizer = object
    monkeypatch.setitem(sys.modules, "predictor", stub)
    try:
        reloaded = importlib.reload(inference)
        assert reloaded.Summarizer is object
    finally:
        monkeypatch.undo()
        importlib.reload(inference)
