# Documentation Index

Welcome to the **uds-summarizer** documentation. The guides are numbered in the order they are taught and meant to be read — start at `01` and proceed step by step.

### Which Guide Should You Read?

```mermaid
flowchart TD
    Q{"What do you want to do?"} --> A["Understand the project<br/>& architecture"] --> P["01-PROJECT.md"]
    Q --> B["Run everything locally<br/>(uv + FastAPI + Docker)"] --> L["02-LOCAL_SETUP.md"]
    Q --> W["Train on a managed GPU<br/>in AWS SageMaker"] --> SM["03-SAGEMAKER.md"]
    Q --> D["Deploy the trained model<br/>endpoint + web UI"] --> INF["04-INFERENCE.md"]
    Q --> M["Measure summary<br/>quality (ROUGE)"] --> EV["05-evaluation.md"]
    Q --> R["Reproduce / track<br/>experiments (W&B, DVC)"] --> EX["06-experiments.md"]
    Q --> O["Add tracing &<br/>observability"] --> OB["07-observability.md"]
    Q --> T["Fix an error or<br/>unexpected behavior"] --> TR["08-TROUBLESHOOTING.md"]
    Q --> G["Operate the stack<br/>from GitHub Actions"] --> AC["04-INFERENCE.md<br/>Steps 9-15"]
```

## Recommended Reading Order

| Step | Guide | Who it's for | What it covers |
|---|---|---|---|
| 01 | **[01-PROJECT.md](01-PROJECT.md)** | Everyone / reviewers | End-to-end pipeline design, data flow, train/inference architecture, and source map. |
| 02 | **[02-LOCAL_SETUP.md](02-LOCAL_SETUP.md)** | Local developers & students | `uv` setup, ingestion → preparation → training, FastAPI serving, Docker builds. |
| 03 | **[03-SAGEMAKER.md](03-SAGEMAKER.md)** | Cloud / MLOps engineers & students | Dry-run-first SageMaker managed GPU training submission, artifact download, and cost controls. |
| 04 | **[04-INFERENCE.md](04-INFERENCE.md)** | Students & demo operators | Step-by-step: package the serving artifact, start/stop the SageMaker real-time endpoint, deploy the Streamlit UI on ECS Express Mode, costs, and cleanup. |
| 05 | **[05-evaluation.md](05-evaluation.md)** | Everyone measuring quality | Held-out ROUGE evaluation and prediction reports. |
| 06 | **[06-experiments.md](06-experiments.md)** | Anyone rerunning experiments | Reproducibility, Weights & Biases tracking, DVC pipeline, and curated quality review. |
| 07 | **[07-observability.md](07-observability.md)** | Operators / reviewers | Optional Logfire tracing, metrics, and telemetry privacy boundaries. |
| 08 | **[08-TROUBLESHOOTING.md](08-TROUBLESHOOTING.md)** | Anyone hitting an error | Fixes for endpoint quota/IAM failures, Fargate tag caching, DNS caching, and local memory/GPU issues. |
| 09 | **[09-GITHUB_ACTIONS.md](09-GITHUB_ACTIONS.md)** | Students operating the stack via CI/CD | Pointer to Part 2 (Steps 9–15) of [04-INFERENCE.md](04-INFERENCE.md): OIDC workflows to start/stop the endpoint, deploy the UI with immutable tags, and destroy the stack. |

## Quick Commands

```sh
# Setup & tests
uv sync --locked --extra dev
uv run --extra dev pytest -q
uv lock --check

# Full local pipeline
uv run summarizer-ingest
uv run summarizer-prepare
uv run summarizer-train
uv run summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
uv run summarizer-quality
uv run summarizer-serve          # local FastAPI on :8000

# Deploy & manage the live inference stack (see 04-INFERENCE.md first)
uv run summarizer-endpoint start       # create endpoint (~6-8 min)
uv run summarizer-endpoint invoke --text-file article.txt
uv run summarizer-endpoint deploy-ui   # Streamlit UI on ECS Express Mode
uv run summarizer-endpoint stop        # endpoint billing stops here
uv run summarizer-endpoint destroy-all # delete every resource the stack created

# Same lifecycle from GitHub Actions (see 04-INFERENCE.md, Steps 9-15)
gh workflow run "Start inference endpoint" --repo <you>/uds-dl-project
gh workflow run "Stop inference endpoint" --repo <you>/uds-dl-project
```
