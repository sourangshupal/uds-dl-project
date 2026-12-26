<div align="center">

![UDS Summarizer Banner](docs/assets/banner.svg)

# 📰 UDS Summarizer

**Local-first, cloud-ready abstractive news summarization with FLAN-T5 & Hugging Face Transformers**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-FFD21E)](https://huggingface.co/docs/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![DVC](https://img.shields.io/badge/DVC-Pipelines-945DD6?logo=dvc&logoColor=white)](https://dvc.org/)
[![W&B](https://img.shields.io/badge/Weights%20%26%20Biases-Tracking-FFBE00?logo=weightsandbiases&logoColor=black)](https://wandb.ai/)

[🚀 Quick Start](#-quick-start) · [✨ Features](#-key-features) · [🏗️ Architecture](#️-architecture) · [☁️ Cloud & UI Branch](#-cloud--ui-deployment-branch) · [📚 Documentation](#-documentation)

</div>

---

## 🌟 Project Description

**UDS Summarizer** is an end-to-end, open-source NLP pipeline that fine-tunes **Google FLAN-T5-base** on the **CNN/DailyMail** dataset (`abisee/cnn_dailymail`, config `3.0.0`) to generate concise news summaries. It covers the full lifecycle: reproducible data ingestion, GPU fine-tuning, held-out ROUGE and quality evaluation, a **FastAPI** inference service, and optional **DVC**, **Weights & Biases**, and **Logfire** integrations.

On this `main` branch, you can run the complete local pipeline and submit dry-run-first **AWS SageMaker** training jobs. Additional deployment work — including a Streamlit UI, GitHub Actions OIDC workflows, and a standalone Google Colab notebook — lives on the [`deployment/aws`](https://github.com/sourangshupal/uds-dl-project/tree/deployment/aws) branch.

![API Preview](docs/assets/preview.svg)

---

## ✨ Key Features

- **📥 Reproducible Data Ingestion:** Downloads a pinned CNN/DailyMail revision (`96df5e6`), validates non-empty articles/highlights, shuffles with seed `42`, and selects configurable train/validation/test subsets.
- **🧠 FLAN-T5 Fine-Tuning:** Uses Hugging Face `Seq2SeqTrainer` with pinned base-model revision, dynamic padding, configurable token limits, learning rate, batch size, and checkpoint resume.
- **📊 Held-Out Evaluation & Quality Review:** Computes ROUGE-1/2/L/Lsum, generation timing, chunk counts, and CUDA peak memory, plus a curated human-review report with repeated-trigram and source-number flags.
- **🔌 Production-Style FastAPI Service:** Exposes `GET /health` and `POST /summarize` with automatic device selection (CUDA → Apple MPS → CPU), 509-token chunking for long articles, and request size limits.
- **🔄 DVC Pipeline & Experiment Tracking:** Defines an `ingest → prepare → train → evaluate → quality` DAG in `dvc.yaml` and supports optional online/offline Weights & Biases logging.
- **🔭 Privacy-Conscious Observability:** Opt-in Logfire instrumentation for FastAPI requests and job spans, deliberately excluding article text, summaries, and request headers.
- **☁️ Capped SageMaker Launcher:** `summarizer-sagemaker` builds a single-instance GPU training request with a hard runtime cap and prints a dry run unless `--submit` is passed.

---

## 🏗️ Architecture

![UDS Summarizer Architecture](docs/assets/architecture.svg)

The ingestion command downloads the full dataset; preparation validates each split and selects reproducible subsets. The trainer saves model weights, tokenizer files, and `run_metadata.json`. Inference loads only that artifact and exposes an HTTP API. Evaluation is separate and never trains a model. SageMaker uses the same trainer, mapping input, output, and checkpoint paths to `/opt/ml` locations.

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.12** and **[uv](https://docs.astral.sh/uv/)**
- ~3 GB of free disk space for the raw dataset (~1.3 GB) and model weights (~1 GB)
- *(Optional)* Docker for container testing

### 1. Clone & Install

```sh
git clone https://github.com/sourangshupal/uds-dl-project.git
cd uds-dl-project

uv sync --locked --extra dev
test -f .env || cp .env.example .env   # Optional: set HF_TOKEN, WANDB_API_KEY, LOGFIRE_TOKEN
```

### 2. Run the Pipeline

```sh
# 1. Download CNN/DailyMail (~1.3 GB)
uv run summarizer-ingest

# 2. Validate, shuffle (seed 42), and select subsets
uv run summarizer-prepare

# 3. Fine-tune FLAN-T5-base
uv run summarizer-train

# 4. Evaluate on the held-out test set
uv run summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json

# 5. Run the curated quality review
uv run summarizer-quality
```

### 3. Start the Inference API

```sh
# Serve artifacts/models/latest (default), or use the base model:
# MODEL_PATH=google/flan-t5-base uv run summarizer-serve
uv run summarizer-serve
```

Test the endpoints from a second terminal:

```sh
curl http://localhost:8000/health

curl -X POST http://localhost:8000/summarize \
  -H 'Content-Type: application/json' \
  -d '{"text":"The city council approved a $2 million library renovation on Tuesday. Work begins in September and the library will remain open."}'
```

### 4. Run Tests

```sh
uv run --extra dev pytest -q
uv lock --check
```

---

## ☁️ Cloud & UI Deployment Branch

For a complete cloud and UI experience, switch to the [`deployment/aws`](https://github.com/sourangshupal/uds-dl-project/tree/deployment/aws) branch, which adds:

- **🖥️ Streamlit Web UI:** A local browser front end for the FastAPI service (`streamlit_app.py`).
- **🔐 GitHub Actions + AWS OIDC:** CloudFormation template for scoped IAM roles, immutable ECR images, AWS Secrets Manager token injection, and runtime-capped SageMaker GPU training + evaluation workflows.
- **⚡ BF16 & Random Training Windows:** BF16 mixed precision on Ampere+ GPUs, random 512-token training windows, and anti-repetition chunk decoding.
- **📓 Standalone Google Colab Notebook:** A 24-cell teaching notebook covering T4/L4/A100 setup, W&B tracking, Hugging Face Hub publishing, and fresh-download inference.

```sh
git fetch origin
git switch deployment/aws
```

---

## 📚 Documentation

| Guide | Description |
|---|---|
| 📖 [Documentation Index](docs/README.md) | Numbered reading order, decision chart, and quick commands |
| 🏗️ [01 · Project Overview & Architecture](docs/01-PROJECT.md) | End-to-end pipeline design, data flow, and source map |
| 💻 [02 · Local Setup](docs/02-LOCAL_SETUP.md) | Setup, `uv` commands, FastAPI, and Docker builds |
| ☁️ [03 · SageMaker GPU Training](docs/03-SAGEMAKER.md) | Dry-run-first managed GPU training submission |
| 🚀 [04 · Inference Deployment](docs/04-INFERENCE.md) | Step-by-step student guide: SageMaker real-time endpoint + Streamlit UI on ECS Express Mode |
| 📊 [05 · Evaluation](docs/05-evaluation.md) | Held-out ROUGE evaluation and prediction reports |
| 🧪 [06 · Experiments & DVC](docs/06-experiments.md) | W&B tracking, reproducibility, and curated quality review |
| 🔭 [07 · Observability](docs/07-observability.md) | Optional Logfire tracing and privacy boundaries |
| 🛠️ [08 · Troubleshooting](docs/08-TROUBLESHOOTING.md) | Fixes for deployment and local workflow errors |
| ⚙️ [09 · GitHub Actions](docs/09-GITHUB_ACTIONS.md) | OIDC workflows to start/stop the endpoint, deploy the UI, and destroy the stack |

---

## 🛠️ Tech Stack

- **Model & Training:** PyTorch, Hugging Face Transformers (`Seq2SeqTrainer`), Datasets, Accelerate, Safetensors
- **Evaluation:** `evaluate`, `rouge-score`, custom heuristic quality checks
- **Serving:** FastAPI, Uvicorn, Pydantic
- **DevOps & Tracking:** uv, DVC, Weights & Biases, Logfire (optional), boto3, Docker

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Please open an issue to discuss proposed changes, keep credentials out of commits, and run `uv run --extra dev pytest -q` before submitting a pull request.

## 📄 License

This project is provided under the **Apache License 2.0** (consistent with the FLAN-T5 model card). CNN/DailyMail data is subject to its original dataset terms of use.
