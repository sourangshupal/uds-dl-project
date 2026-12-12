# Local Development

The complete local guide — installation, every `uv` pipeline command, the Streamlit UI, pytest, and Docker builds — is in **[LOCAL_SETUP.md](LOCAL_SETUP.md)**.

## Quick Start

```sh
uv sync --locked --extra dev --extra ui
uv run --locked --extra dev --extra ui pytest -q

uv run --locked summarizer-ingest
uv run --locked summarizer-prepare
uv run --locked summarizer-train
uv run --locked summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
uv run --locked summarizer-serve
```

In a second terminal, start the Streamlit UI at http://localhost:8501:

```sh
uv run --locked --extra ui streamlit run streamlit_app.py --server.address 127.0.0.1
```

The API uses `artifacts/models/latest` by default (override with `MODEL_PATH`). Long articles are split into 509-token chunks, summarized with `no_repeat_ngram_size=3` and `repetition_penalty=1.2`, and concatenated; check outputs for unsupported facts. See [LOCAL_SETUP.md](LOCAL_SETUP.md) for Docker and GPU details.
