import pytest
from summarizer.data.validate import valid_record
from summarizer.training.sagemaker import adapt_config
from summarizer.training.train import select_window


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


def test_select_window_keeps_short_articles_unchanged():
    ids = list(range(20))
    assert select_window(ids, 20, seed=42) == ids
    assert select_window(ids, 50, seed=42) == ids


def test_select_window_is_seeded_and_reaches_late_tokens():
    ids = list(range(1000))
    first = select_window(ids, 100, seed=7)
    assert len(first) == 100
    assert select_window(ids, 100, seed=7) == first
    windows = [select_window(ids, 100, seed=42 + i) for i in range(30)]
    assert len({w[0] for w in windows}) > 1
    assert any(w[-1] > 900 for w in windows)
    assert all(w == ids[ids.index(w[0]):ids.index(w[0]) + 100] for w in windows)
