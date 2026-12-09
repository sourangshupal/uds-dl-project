import logging
from unittest.mock import Mock

from summarizer import observability
from summarizer.training.train import LogfireTrainerCallback


def test_disabled_without_token(monkeypatch):
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    monkeypatch.setattr(observability, "_configured", False)
    configure = Mock()
    monkeypatch.setattr(observability.logfire, "configure", configure)
    assert not observability.configure_observability()
    assert configure.call_args.kwargs["send_to_logfire"] is False


def test_fastapi_instrumentation_drops_request_values(monkeypatch):
    monkeypatch.setattr(observability, "configure_observability", lambda: True)
    instrument = Mock()
    monkeypatch.setattr(observability.logfire, "instrument_fastapi", instrument)
    app = object()
    observability.instrument_api(app)
    kwargs = instrument.call_args.kwargs
    assert kwargs["capture_headers"] is False
    assert kwargs["request_attributes_mapper"](None, {"values": {"text": "private article"}, "errors": []}) is None


def test_training_callback_records_only_numeric_metrics(monkeypatch):
    info = Mock()
    monkeypatch.setattr("summarizer.training.train.logfire.info", info)
    state = Mock(is_world_process_zero=True, global_step=12)
    LogfireTrainerCallback().on_log(None, state, None, logs={"loss": 1.5, "text": "private", "flag": True})
    assert info.call_args.kwargs == {"step": 12, "metrics": {"loss": 1.5}}
