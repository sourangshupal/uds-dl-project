import json
from pathlib import Path

try:
    from summarizer.inference.predictor import Summarizer
except ImportError:  # flat sourcedir served inside the SageMaker container
    from predictor import Summarizer  # type: ignore[no-redef]

MAX_TEXT_CHARS = 100_000


def model_fn(model_dir: str) -> Summarizer:
    root = Path(model_dir)
    if not (root / "config.json").is_file():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "config.json").is_file():
                root = child
                break
        else:
            raise FileNotFoundError(f"No model config.json found in {model_dir} or its subdirectories")
    return Summarizer(str(root))


def input_fn(body: bytes, content_type: str) -> str:
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type {content_type!r}; expected application/json")
    text = json.loads(body)["text"]
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text exceeds the maximum of {MAX_TEXT_CHARS:,} characters")
    return text


def predict_fn(text: str, model: Summarizer) -> dict:
    return model.summarize(text)


def output_fn(prediction: dict, accept: str) -> tuple[str, str]:
    return json.dumps(prediction), "application/json"
