from summarizer.training.tracking import wandb_enabled


def test_wandb_is_opt_in(monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert not wandb_enabled()
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert wandb_enabled()
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_API_KEY", "not-a-real-key")
    assert not wandb_enabled()
