from pathlib import Path
import yaml


def load_config(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    return data
