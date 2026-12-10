import json
from unittest.mock import Mock
import pytest
from summarizer.training import secret_bootstrap


def test_secret_bootstrap_loads_only_approved_keys(monkeypatch):
    fake = Mock()
    fake.get_secret_value.return_value = {"SecretString": json.dumps({"HF_TOKEN": "example-hf", "WANDB_API_KEY": "example-wandb", "UNSAFE_OVERRIDE": "ignored"})}
    monkeypatch.setattr(secret_bootstrap.boto3, "client", lambda service: fake)
    monkeypatch.setenv("HF_TOKEN", "original")
    monkeypatch.setenv("WANDB_API_KEY", "original")
    monkeypatch.delenv("UNSAFE_OVERRIDE", raising=False)
    secret_bootstrap.load_secret("test-secret")
    assert secret_bootstrap.os.environ["HF_TOKEN"] == "example-hf"
    assert secret_bootstrap.os.environ["WANDB_API_KEY"] == "example-wandb"
    assert "UNSAFE_OVERRIDE" not in secret_bootstrap.os.environ
    fake.get_secret_value.assert_called_once_with(SecretId="test-secret")


def test_secret_bootstrap_rejects_invalid_value(monkeypatch):
    fake = Mock()
    fake.get_secret_value.return_value = {"SecretString": '{"HF_TOKEN": 123}'}
    monkeypatch.setattr(secret_bootstrap.boto3, "client", lambda service: fake)
    with pytest.raises(ValueError):
        secret_bootstrap.load_secret("test-secret")
