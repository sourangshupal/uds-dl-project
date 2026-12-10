import logging
from unittest.mock import Mock
import pytest

from summarizer import observability
from summarizer.training.train import LogfireTrainerCallback, mixed_precision_args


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


def test_training_callback_rejects_non_finite_loss():
    state = Mock(is_world_process_zero=True, global_step=10)
    with pytest.raises(RuntimeError, match="Non-finite grad_norm"):
        LogfireTrainerCallback().on_log(None, state, None, logs={"loss": 0.0, "grad_norm": float("nan")})


def test_cuda_prefers_bf16_over_fp16(monkeypatch):
    monkeypatch.setattr("summarizer.training.train.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("summarizer.training.train.torch.cuda.is_bf16_supported", lambda: True)
    assert mixed_precision_args() == {"bf16": True, "fp16": False}
