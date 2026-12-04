import os


def adapt_config(cfg: dict) -> dict:
    result = dict(cfg)
    result["data_dir"] = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
    result["output_dir"] = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    result["checkpoint_dir"] = "/opt/ml/checkpoints"
    return result
