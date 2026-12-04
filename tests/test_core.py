import pytest
from summarizer.data.validate import valid_record
from summarizer.training.sagemaker import adapt_config


def test_records_need_nonempty_article_and_highlights():
    assert valid_record({"article": "News", "highlights": "Summary"})
    assert not valid_record({"article": "  ", "highlights": "Summary"})
    assert not valid_record({"article": "News"})


def test_sagemaker_paths_override_local_config(monkeypatch):
    monkeypatch.setenv("SM_CHANNEL_TRAINING", "/input")
    monkeypatch.setenv("SM_MODEL_DIR", "/model")
    original = {"data_dir": "local", "output_dir": "local", "checkpoint_dir": "local"}
    cfg = adapt_config(original)
    assert (cfg["data_dir"], cfg["output_dir"], cfg["checkpoint_dir"]) == ("/input", "/model", "/opt/ml/checkpoints")
    assert original["data_dir"] == "local"
