<div align="center">

![UDS Summarizer Banner](docs/assets/banner.svg)

# 📰 UDS Summarizer

**Local-first, cloud-ready abstractive news summarization with FLAN-T5 & Hugging Face Transformers**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-FFD21E)](https://huggingface.co/docs/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker%20AI-FF9900?logo=amazonaws&logoColor=white)](docs/AWS.md)
[![Google Colab](https://img.shields.io/badge/Google-Colab%20Ready-F9AB00?logo=googlecolab&logoColor=white)](docs/GOOGLE_COLAB.md)

[🚀 Quick Start](#-quick-start) · [✨ Features](#-key-features) · [🏗️ Architecture](#️-architecture) · [📊 Results](#-verified-results) · [📚 Documentation](#-documentation)

</div>

---

## 🌟 Project Description

**UDS Summarizer** is an end-to-end, open-source NLP pipeline that fine-tunes **Google FLAN-T5-base** on the **CNN/DailyMail** dataset (`abisee/cnn_dailymail`, config `3.0.0`) to generate concise news summaries. It takes you from raw data ingestion and quality-checked GPU fine-tuning all the way to a production-style **FastAPI** service, an interactive **Streamlit** web app, and versioned model publishing on the **Hugging Face Hub**.

Run it anywhere: on your **local laptop** (Apple Silicon MPS, NVIDIA CUDA, or CPU), on **AWS SageMaker AI** with GitHub Actions OIDC, or in **Google Colab** with a single self-contained notebook.

![API & Streamlit Preview](docs/assets/preview.svg)

---

## ✨ Key Features

- **📥 Reproducible Data Ingestion:** Pinned CNN/DailyMail revision (`96df5e6`), non-empty record validation, seeded shuffling (`seed=42`), and configurable train/validation/test subsets (default 2,000 / 100 / 100).
- **🎯 Quality-First Workflow:** Evaluates the **untrained baseline before fine-tuning** using held-out ROUGE-1/2/L/Lsum plus heuristic checks for repeated trigrams, duplicate sentences, and unsupported numbers, alongside a 4-case human-review suite.
- **🧠 Smarter Training Windows:** Replaces naive prefix truncation with **deterministic random 512-token windows** (`select_window`) so the model learns from middle and ending passages, not just news lead paragraphs.
- **⚡ GPU-Aware Mixed Precision:** Automatically selects **BF16 + TF32** on Ampere+ GPUs (A100, L4, A10G) to prevent FLAN-T5 FP16 overflow (`NaN` loss), with a fail-fast `NonFiniteLossCallback`.
- **🚫 Anti-Repetition Decoding:** Splits long articles into 509-token chunks and generates summaries with beam search (`num_beams=4`, `no_repeat_ngram_size=3`, `repetition_penalty=1.2`).
- **🔌 FastAPI + Streamlit Interface:** Clean REST endpoints (`GET /health`, `POST /summarize`) with token-count metadata and a user-friendly local Streamlit front end.
- **☁️ Secure AWS CI/CD:** GitHub Actions authenticates via **OIDC** (no stored AWS keys), publishes immutable **ECR** images, retrieves secrets from **AWS Secrets Manager**, and runs runtime-capped **SageMaker** jobs.
- **📓 Standalone Google Colab Notebook:** A 24-cell, heavily commented teaching notebook (`notebooks/colab_summarizer_training.ipynb`) covering T4/L4/A100 setup, W&B tracking, HF Hub upload, and fresh-download inference — verified live on an L4 GPU.
- **📊 Observability & Experiment Tracking:** Built-in **Weights & Biases** tracking and optional **Logfire** request/job tracing, plus **DVC** pipeline definitions.

---

## 🏗️ Architecture

![UDS Summarizer Architecture](docs/assets/architecture.svg)

The ingestion and preparation stages build a versioned Hugging Face `DatasetDict`. Before training, a baseline quality check records ROUGE and quality flags. Training uses the same `Seq2SeqTrainer` code locally, in SageMaker (`/opt/ml` paths), or in Colab. Evaluation is completely separate from training and produces ROUGE scores, per-article quality flags, and timing/chunk metadata.

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.12** and **[uv](https://docs.astral.sh/uv/)**
- ~3 GB of free disk space for the raw dataset (~1.3 GB) and model weights (~1 GB)
- *(Optional)* Docker Desktop for container tests

### 1. Clone & Install

```sh
git clone https://github.com/sourangshupal/uds-dl-project.git
cd uds-dl-project
git switch deployment/aws

uv sync --locked --extra dev --extra ui
test -f .env || cp .env.example .env   # Add HF_TOKEN / WANDB_API_KEY if desired
```

### 2. Run the Full Pipeline Locally

```sh
# 1. Download CNN/DailyMail (~1.3 GB)
uv run --locked summarizer-ingest

# 2. Validate, shuffle (seed 42), and select subsets
uv run --locked summarizer-prepare

# 3. Fine-tune FLAN-T5-base
uv run --locked summarizer-train

# 4. Evaluate on the held-out test set + curated quality review
uv run --locked summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
uv run --locked summarizer-quality

# 5. Start the FastAPI service
uv run --locked summarizer-serve
```

### 3. Try the API & Streamlit UI

In a second terminal, start the web UI:

```sh
uv run --locked --extra ui streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open **http://localhost:8501**, or test the REST API directly:

```sh
curl http://localhost:8000/health

curl -X POST http://localhost:8000/summarize \
  -H 'Content-Type: application/json' \
  -d '{"text":"The city council approved a $2 million library renovation on Tuesday. Work begins in September and the library will remain open."}'
```

### 4. Run Tests

```sh
uv run --locked --extra dev --extra ui pytest -q
```

---

## ☁️ Cloud & Colab Options

### AWS SageMaker AI (GitHub Actions + OIDC)

Deploy the CloudFormation stack (`infra/aws-training.yaml`) once to create the GitHub OIDC role, SageMaker execution role, and ECR repository. Then run the bounded GPU pipeline:

```sh
# Publish training image → prepare S3 data → train (1h cap) → evaluate
gh workflow run "Publish training image" --ref deployment/aws
gh workflow run "Prepare training data" --ref deployment/aws
gh workflow run "Run bounded SageMaker training" --ref deployment/aws \
  -f data_s3="s3://<bucket>/uds-summarizer/datasets/<run>/" \
  -f image_digest="sha256:<digest>" -f max_runtime_seconds="3600"
gh workflow run "Evaluate SageMaker model" --ref deployment/aws -f job_name="uds-<run_id>-1"
```

📖 **Full guide:** [docs/AWS.md](docs/AWS.md)

### Google Colab (Standalone 24-Cell Notebook)

Upload [`notebooks/colab_summarizer_training.ipynb`](notebooks/colab_summarizer_training.ipynb) to Colab, add `HF_TOKEN` (and optionally `WANDB_API_KEY`) in Colab Secrets, set your `hf_model_repo` in Cell 4, and run all cells. It auto-configures FP16 on T4 or BF16 + TF32 on L4/A100, pushes weights to the Hub, and reloads them for prediction.

📓 **Notebook guide & MCP setup:** [docs/GOOGLE_COLAB.md](docs/GOOGLE_COLAB.md)

---

## 📊 Verified Results

| Run | GPU | Train Samples | Train / Val Loss | ROUGE-1 | ROUGE-Lsum | Repeated-Trigram / Duplicate Articles |
|---|---|---:|---|---:|---:|---|
| AWS smoke (`uds-48511912651-1`) | A10G (`ml.g5.xlarge`) | 1,000 | 1.996 / 1.641 | 0.3378 | 0.2859 | 66 / 20 *(pre-decoding fix)* |
| AWS benchmark (`uds-48723138629-1`) | A10G, BF16, batch 4 | 2,000 | 2.307 / 1.966 | 0.3691 | 0.3073 | 36 / 0 |
| Colab notebook | L4, BF16 + TF32 | 2,000 | 2.310 / 1.967 | 0.3698 | 0.3095 | 34 / 0 |

> **Note on factuality:** ROUGE measures lexical overlap, not factual accuracy. Long articles are summarized chunk-by-chunk and may still repeat facts across chunks or hallucinate on context-poor middle passages. Always review important names and numbers.

🤗 **Published model:** [paulvision/flan-t5-cnn-dailymail](https://huggingface.co/paulvision/flan-t5-cnn-dailymail)

---

## 📚 Documentation

| Guide | Description |
|---|---|
| 📖 [Documentation Index](docs/README.md) | Start here to navigate all guides |
| 🏗️ [Project Overview & Architecture](docs/PROJECT.md) | Design decisions, source map, results, and roadmap |
| 💻 [Local Setup & Testing](docs/LOCAL_SETUP.md) | Complete `uv`, Streamlit, pytest, and Docker commands |
| ☁️ [AWS Deployment Guide](docs/AWS.md) | From-scratch IAM, CLI, OIDC, Secrets Manager, and SageMaker setup |
| 📓 [Google Colab & Colab MCP](docs/GOOGLE_COLAB.md) | Notebook walkthrough and headless agent execution |
| 📊 [Evaluation & Quality](docs/evaluation.md) | ROUGE metrics and the curated quality review suite |
| 🧪 [Experiments & DVC](docs/experiments.md) | W&B tracking and DVC pipeline usage |
| 🔭 [Observability](docs/observability.md) | Optional Logfire tracing and privacy boundaries |
| 🛠️ [Troubleshooting](docs/TROUBLESHOOTING.md) | Solutions for common GPU, secrets, and cloud issues |

---

## 🛠️ Tech Stack

- **Model & Training:** PyTorch, Hugging Face Transformers (`Seq2SeqTrainer`), Datasets, Accelerate, Safetensors
- **Evaluation:** `evaluate`, `rouge-score`, custom heuristic quality checks
- **Serving:** FastAPI, Uvicorn, Pydantic, Streamlit
- **Cloud & DevOps:** AWS SageMaker AI, ECR, S3, IAM OIDC, Secrets Manager, GitHub Actions, Docker, uv, DVC
- **Tracking:** Weights & Biases, Logfire (optional)

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Please open an issue to discuss proposed changes, keep secrets out of commits, and run `uv run --locked --extra dev --extra ui pytest -q` before submitting a pull request.

## 📄 License

This project is provided under the **Apache License 2.0** (consistent with the FLAN-T5 model card). CNN/DailyMail data is subject to its original dataset terms of use.
