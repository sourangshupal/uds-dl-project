# Documentation Index

Welcome to the **uds-summarizer** documentation. Use this page to find the guide for your workflow.

### Which Guide Should You Read?

```mermaid
flowchart TD
    Q{"What do you want to do?"} --> A["Understand the project<br/>& architecture"] --> P["PROJECT.md"]
    Q --> B["Run everything locally<br/>(uv + Streamlit + Docker)"] --> L["LOCAL_SETUP.md"]
    Q --> C["Deploy GPU training<br/>on AWS SageMaker"] --> W["AWS.md"]
    Q --> D["Train in Colab or test<br/>via the Colab MCP server"] --> G["GOOGLE_COLAB.md"]
    Q --> E["Fix an error or<br/>unexpected behavior"] --> T["TROUBLESHOOTING.md"]
```

## Start Here

| Guide | Who it's for | What it covers |
|---|---|---|
| **[PROJECT.md](PROJECT.md)** | Everyone / reviewers | Project goals, end-to-end architecture, source map, key design decisions, verified results, and limitations. |
| **[LOCAL_SETUP.md](LOCAL_SETUP.md)** | Local developers & students | Step-by-step `uv` setup, data ingestion, fine-tuning, evaluation, FastAPI, Streamlit UI, pytest, and Docker. |
| **[AWS.md](AWS.md)** | Cloud / MLOps engineers | From-scratch AWS setup: IAM user, CLI, CloudFormation (OIDC + ECR + SageMaker), Secrets Manager, GitHub Actions, costs, and cleanup. |
| **[GOOGLE_COLAB.md](GOOGLE_COLAB.md)** | Colab users & agent testers | Running the 24-cell Colab notebook on T4/L4/A100, HF Hub publishing, and setting up the hosted Colab MCP server. |
| **[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** | Anyone hitting an error | Fixes for FP16 NaN loss, CUDA OOM, `.env` loading, SageMaker region/ARN issues, and Colab MCP scope/stream quirks. |

## Specialized Topics

- **[evaluation.md](evaluation.md):** Held-out ROUGE evaluation, quality heuristics, and the curated 4-case review suite.
- **[experiments.md](experiments.md):** Reproducibility, Weights & Biases tracking, and DVC pipeline usage.
- **[observability.md](observability.md):** Optional Logfire tracing, metrics, and telemetry privacy boundaries.

## Quick Commands

```sh
# Local setup & test
uv sync --locked --extra dev --extra ui
uv run --locked --extra dev --extra ui pytest -q

# Full local pipeline
uv run --locked summarizer-ingest
uv run --locked summarizer-prepare
uv run --locked summarizer-train
uv run --locked summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
uv run --locked summarizer-quality
uv run --locked summarizer-serve
```
