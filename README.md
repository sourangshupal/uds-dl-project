# Local-first news summarizer

A Hugging Face Transformers project for ingesting CNN/DailyMail, fine-tuning FLAN-T5-base, evaluating summaries, serving a separate inference API and running managed GPU training on SageMaker AI.

## Start locally after cloning

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and network access to
Hugging Face for the first model download. Run the commands from the repository
root. The Streamlit application and AWS deployment work are on `deployment/aws`;
that branch must be published before it can be checked out from a fresh clone.

```sh
git clone https://github.com/sourangshupal/uds-dl-project.git
cd uds-dl-project
git switch deployment/aws
```

1. **Install dependencies** and optionally create a local environment file. The
   second command preserves an existing `.env`; see `.env.example` for the optional
   Hugging Face, Logfire, and Weights & Biases settings.

   ```sh
   uv sync --locked --extra dev --extra ui
   test -f .env || cp .env.example .env
   ```

2. **Start the API** in the first terminal. A fresh clone does not include the
   trained model, so this command downloads and runs the base FLAN-T5 model on first
   use. Loading can take a while; leave the terminal running.

   ```sh
   MODEL_PATH=google/flan-t5-base uv run --locked --extra ui summarizer-serve
   ```

3. **Start Streamlit** in a second terminal, also from the repository root:

   ```sh
   uv run --locked --extra ui streamlit run streamlit_app.py --server.address 127.0.0.1
   ```

Open **http://localhost:8501**, paste an article, and select **Summarize**. The UI
calls `http://127.0.0.1:8000` unless `SUMMARIZER_API_URL` is set. Both services must
remain running. This is a local test interface without user authentication; check
generated names, numbers and other important facts against the article.

To use a previously trained local artifact instead, start the API without the
`MODEL_PATH=...` prefix after placing the model in `artifacts/models/latest` (or
set `MODEL_PATH` to its directory). Model artifacts, data and `.env` are Git-ignored
and are not included in a clone.

### Optional: prepare data and train locally

```sh
uv run --locked --extra ui summarizer-ingest
uv run --locked --extra ui summarizer-prepare
uv run --locked --extra ui summarizer-train
uv run --locked --extra ui summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
```

The default selection is 2,000 training records and 100 each for validation and
test, but ingestion downloads the full dataset. Downloads and training require
time and disk space; training can be slow without a GPU. Adjust `configs/data.yaml`
and `configs/train.yaml` as needed.

## Documentation

See the **[documentation index](docs/README.md)** for full guides:
- [Project overview & architecture](docs/PROJECT.md)
- [Local setup, training & Streamlit testing](docs/LOCAL_SETUP.md)
- [AWS deployment guide](docs/AWS.md)
- [Google Colab & Colab MCP guide](docs/GOOGLE_COLAB.md)
- [Troubleshooting & FAQ](docs/TROUBLESHOOTING.md)

### Test the API and project

```sh
curl http://localhost:8000/health
curl -X POST http://localhost:8000/summarize -H 'Content-Type: application/json' -d '{"text":"A news article goes here."}'
uv run --locked --extra dev --extra ui pytest -q
```

The health check becomes available after the model loads. Long inputs are split
into token-sized chunks, summarized independently, and concatenated; the response
reports the chunk count.

For cloud training see [SageMaker instructions](docs/sagemaker.md). No cloud resources are created by the default workflow.

Optional Logfire instrumentation is described in [observability](docs/observability.md).
For W&B, Hugging Face credentials, DVC, and curated quality review, see [experiments](docs/experiments.md).
AWS deployment work and SageMaker container tests are described in [deployment](deployment.md).
