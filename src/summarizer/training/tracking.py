"""Opt-in Weights & Biases tracking without logging text or model artifacts."""
import os


def wandb_enabled() -> bool:
    mode = os.getenv("WANDB_MODE", "").strip().lower()
    if mode == "disabled":
        return False
    return mode == "offline" or bool(os.getenv("WANDB_API_KEY", "").strip())
