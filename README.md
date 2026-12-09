# Local-first news summarizer

A Hugging Face Transformers project for ingesting CNN/DailyMail, fine-tuning FLAN-T5-base, evaluating summaries, serving a separate inference API and running managed GPU training on SageMaker AI.

## Start locally

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker for container testing, network access to Hugging Face, and optionally an NVIDIA GPU. The existing `.venv` can be reused.

```sh
uv sync --extra dev
uv run summarizer-ingest
uv run summarizer-prepare
uv run summarizer-train
uv run summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
uv run summarizer-serve
```

The initial config selects 1,000 training records and 100 each for validation and test. Downloading the raw dataset still downloads the full dataset. Change `configs/data.yaml` to scale up. Training and downloads require time, disk space and network access; CPU training can be very slow. See [local instructions](docs/local-development.md) and [evaluation](docs/evaluation.md).

Try the API:

```sh
curl -X POST http://localhost:8000/summarize -H 'Content-Type: application/json' -d '{"text":"A news article goes here."}'
```

`GET /health` is available after the model loads. Long inputs are split into token-sized chunks, each summarized independently; chunk summaries are concatenated. The response includes the chunk count.

For cloud training see [SageMaker instructions](docs/sagemaker.md). No cloud resources are created by the default workflow.

Optional Logfire instrumentation is described in [observability](docs/observability.md).
For W&B, Hugging Face credentials, DVC, and curated quality review, see [experiments](docs/experiments.md).
