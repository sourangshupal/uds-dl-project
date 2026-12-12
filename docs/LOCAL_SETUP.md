# Local Setup, Training, Inference & Testing

This guide covers running the entire news summarization pipeline on your own machine using [`uv`](https://docs.astral.sh/uv/) — from data ingestion and fine-tuning to the FastAPI service, the Streamlit UI, Docker containers, and automated tests.

### Local Workflow at a Glance

```mermaid
flowchart TD
    A["1. uv sync --locked --extra dev --extra ui"] --> B["2. uv run summarizer-ingest<br/>Downloads raw CNN/DailyMail (~1.3 GB)"]
    B --> C["3. uv run summarizer-prepare<br/>Validate, shuffle (seed 42), select 2k/100/100"]
    C --> D["4. uv run summarizer-train<br/>Random 512-token windows → FLAN-T5-base"]
    D --> E["artifacts/models/latest<br/>+ artifacts/checkpoints"]
    E --> F["5a. uv run summarizer-evaluate<br/>ROUGE + repetition/number flags"]
    E --> G["5b. uv run summarizer-quality<br/>4-case curated human review"]
    E --> H["6. uv run summarizer-serve<br/>FastAPI on localhost:8000"]
    H --> I["7. streamlit run streamlit_app.py<br/>Web UI on localhost:8501"]
    J["uv run pytest -q"] -. verifies .-> D
    J -. verifies .-> H
```

## 1. Prerequisites

- **Python 3.12** (pinned in `.python-version`; `uv` installs it automatically if missing).
- **[uv](https://docs.astral.sh/uv/)** package manager (`brew install uv` on macOS, or see the uv install docs).
- **Disk space:** ~3 GB free for the raw CNN/DailyMail download (~1.3 GB), prepared subsets, and model weights (~1 GB).
- **Hardware:** Apple Silicon (uses Metal/MPS), an NVIDIA GPU (uses CUDA), or a CPU (slowest).
- **Optional:** [Docker Desktop](https://www.docker.com/) for container builds and contract tests.

## 2. Clone & Install Dependencies

```sh
git clone https://github.com/sourangshupal/uds-dl-project.git
cd uds-dl-project
git switch deployment/aws

# Install locked dependencies, including dev tools (pytest) and the Streamlit UI extra.
uv sync --locked --extra dev --extra ui

# Create a local .env only if you do not already have one (never overwrite existing secrets).
test -f .env || cp .env.example .env
```

`.env` is loaded from the **current working directory** at startup. Always run commands from the repository root. Supported entries (all optional except `HF_TOKEN` if you hit Hugging Face rate limits):

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Hugging Face access token (avoids anonymous download rate limits). |
| `MODEL_PATH` | Model directory or Hub ID served by the API (default: `artifacts/models/latest`). |
| `SUMMARIZER_API_URL` | URL the Streamlit UI calls (default: `http://127.0.0.1:8000`). |
| `WANDB_API_KEY` / `WANDB_PROJECT` | Enables online Weights & Biases tracking. |
| `WANDB_MODE` | Set to `offline` to record W&B locally without a key, or `disabled` to turn W&B off. |
| `LOGFIRE_TOKEN` | Optional Logfire observability write token (see [observability.md](observability.md)). |

> **Security:** Never commit `.env` or paste token values into source files, notebooks, or chat. Verify the lockfile anytime with `uv lock --check`.

## 3. End-to-End Pipeline Commands

Run these commands in order from the repository root. Large downloads and training write to Git-ignored `data/` and `artifacts/` directories.

### Step 1: Ingest raw data from Hugging Face

```sh
uv run --locked summarizer-ingest
```

Downloads `abisee/cnn_dailymail` (config `3.0.0`, revision `96df5e6`) into `data/raw/cnn_dailymail`. The full dataset is downloaded before any subset is selected.

### Step 2: Validate & prepare splits

```sh
uv run --locked summarizer-prepare
```

Filters out empty articles/highlights, shuffles with seed `42`, and saves a Hugging Face `DatasetDict` to `data/prepared/cnn_dailymail`.

Default subset sizes are configured in `configs/data.yaml`:

```yaml
limits:
  train: 2000
  validation: 100
  test: 100
```

Reduce `train` (e.g., to `100`) for a quick pipeline smoke test before running a full fine-tune.

### Step 3: Fine-tune FLAN-T5-base

```sh
uv run --locked summarizer-train
```

Reads `configs/train.yaml`:

- **Base model:** `google/flan-t5-base` (pinned revision `7bcac572...`).
- **Tokenization:** Prepends `summarize: ` and samples a **deterministic random 512-token window** from each article (so middle and ending passages are represented, not just the lead paragraph). Targets are truncated to 128 tokens.
- **Batching:** `batch_size: 4`, `gradient_accumulation_steps: 2` (effective batch size 8), 1 epoch, learning rate `5e-5`.
- **Precision:** Uses BF16 on Ampere+ CUDA GPUs (`fp16` fallback on older GPUs, FP32/MPS otherwise).
- **Outputs:** Saves the model, tokenizer, and `run_metadata.json` to `artifacts/models/latest`, with rolling checkpoints in `artifacts/checkpoints`.
- **Resume:** Re-run with `uv run --locked summarizer-train --resume` to resume from the latest checkpoint.

To use less memory on a small GPU or laptop, lower `batch_size` in `configs/train.yaml` (e.g. `batch_size: 2`, `gradient_accumulation_steps: 4`) or reduce `max_input_tokens`.

### Step 4: Evaluate on the held-out test set

```sh
# Quick 1-article smoke test
uv run --locked summarizer-evaluate --model artifacts/models/latest --limit 1 --output artifacts/evaluations/finetuned-smoke.json

# Full held-out test evaluation (100 articles)
uv run --locked summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
```

The report includes ROUGE-1/2/L/Lsum, per-article chunk counts and timing, per-article quality flags, and aggregate repetition/duplicate-sentence/unsupported-number counts. Evaluation reports contain generated summaries and reference text — keep them private if your data is sensitive.

### Step 5: Run the curated quality review

```sh
uv run --locked summarizer-quality --model artifacts/models/latest --output artifacts/evaluations/quality-review.json
```

Generates summaries for the 4 cases in `configs/quality_cases.jsonl` (budget, medicine, election, and a multi-chunk `transit` case) with heuristic flags for human review. ROUGE and heuristic flags do **not** prove factuality — inspect names, numbers, and claims manually.

## 4. Run the FastAPI Inference Service

```sh
# Serve artifacts/models/latest (default)
uv run --locked summarizer-serve

# Or serve the base model without training first
MODEL_PATH=google/flan-t5-base uv run --locked summarizer-serve
```

Once the model finishes loading, test the endpoints from a second terminal:

```sh
curl http://localhost:8000/health

curl -X POST http://localhost:8000/summarize \
  -H 'Content-Type: application/json' \
  -d '{"text":"The city council approved a $2 million library renovation on Tuesday. Work begins in September and the library will remain open."}'
```

The API accepts up to 100,000 characters and splits long articles into 509-token chunks, summarizing each chunk with beam search (`num_beams=4`, `no_repeat_ngram_size=3`, `repetition_penalty=1.2`) and concatenating the results.

## 5. Test the Streamlit UI Locally

Keep the FastAPI service running in terminal 1, then start Streamlit in terminal 2:

```sh
uv run --locked --extra ui streamlit run streamlit_app.py --server.address 127.0.0.1
```

1. Open **http://localhost:8501** in your browser.
2. Paste a news article and click **Summarize**.
3. The UI calls `http://127.0.0.1:8000` by default. To point it at another API instance, set `SUMMARIZER_API_URL`:

   ```sh
   SUMMARIZER_API_URL=http://127.0.0.1:8000 uv run --locked --extra ui streamlit run streamlit_app.py
   ```

This UI is for local testing only — it has no authentication and should not be exposed publicly without an access-control layer.

## 6. Run Automated Tests

```sh
# Full unit and integration test suite (uses small fixtures; no full dataset/model download)
uv run --locked --extra dev --extra ui pytest -q

# Optional: check the DVC pipeline graph without triggering downloads or training
uv run --locked dvc dag
uv run --locked dvc repro --dry
```

## 7. Local Docker Testing (Optional)

Start Docker Desktop first. Build contexts exclude `.env`, `data/`, and `artifacts/`.

### Inference container

```sh
docker build -f docker/Dockerfile.inference -t uds-summarizer-inference .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/artifacts/models/latest:/model:ro" \
  -e MODEL_PATH=/model \
  uds-summarizer-inference
```

### SageMaker inference contract container

Uses a tiny randomly initialized model to verify the port `8080`, `/ping`, `/invocations`, and `serve` entrypoint contract:

```sh
docker build -f docker/Dockerfile.sagemaker-inference -t uds-sagemaker-inference:test .
uv run --locked --extra dev sh scripts/test_sagemaker_container.sh uds-sagemaker-inference:test
```

### Training container (Linux + NVIDIA Container Toolkit)

macOS Docker cannot pass through an NVIDIA GPU; run this on a Linux CUDA host:

```sh
docker build -f docker/Dockerfile.train -t uds-summarizer-train .
docker run --rm --gpus all \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  uds-summarizer-train
```

For cloud deployment, see [AWS.md](AWS.md) and [GOOGLE_COLAB.md](GOOGLE_COLAB.md). If you hit errors, check [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
