# Experiments, reproducibility and quality review

### DVC Pipeline & Experiment Tracking

```mermaid
flowchart LR
    A["dvc: ingest<br/>summarizer-ingest"] --> B["dvc: prepare<br/>summarizer-prepare"]
    B --> C["dvc: train<br/>summarizer-train"]
    C --> D["dvc: evaluate<br/>summarizer-evaluate"]
    C --> E["dvc: quality<br/>summarizer-quality"]
    C --> F["W&B run:<br/>loss, lr, eval_loss"]
    D --> G["W&B run:<br/>ROUGE + quality counts"]
    E --> G
```

Copy `.env.example` to `.env` and set `HF_TOKEN` for authenticated Hugging Face
Hub requests. The app loads `.env` from its current working directory before SDK
imports; existing environment variables take precedence. Hugging Face, W&B and
Logfire use separate credentials. Set `WANDB_API_KEY` and `WANDB_PROJECT` to
enable W&B online, or `WANDB_MODE=offline` to record W&B runs locally without a
key. Set `WANDB_MODE=disabled` to disable it even if a key exists. W&B receives
training configuration and numeric metrics, and a separate evaluation run with
numeric scores; generated summaries and datasets are not explicitly uploaded.
The curated review job also logs aggregate flag counts, not source text.
Review W&B's own settings and metadata capture before using sensitive data.
`LOGFIRE_TOKEN` enables the separate Logfire integration.

The FLAN-T5 revision in `configs/train.yaml` is pinned to the exact commit used
for the local run; the dataset revision and subset seed are also configured. To
view the pipeline use `uv run dvc dag`; use `uv run dvc repro` to execute it or
`uv run dvc exp run` to record an experiment. These commands may perform expensive
downloads and training. Outputs are marked persistent but reruns can still modify
their contents. DVC's local cache is not a backup: configure an appropriate DVC
remote and access credentials before sharing or relying on it for recovery. The
repository does not include a remote or publish any files automatically. The first
full reproduction will create `dvc.lock`; the pre-existing model was trained before
this pipeline definition and is not claimed as a DVC-recorded run. Git-track the
pipeline files before using DVC's Git-based experiment management.

Run `uv run summarizer-quality` to create a review report using the small curated
cases in `configs/quality_cases.jsonl`. Review each result's factuality and coverage,
record notes in `human_review`, and compare with the source and reference. The
repeated-trigram and source-number flags are rough signals: they can have false
positives or miss unsupported claims, and are not factuality scores. Four synthetic
cases (three single-chunk and one multi-chunk) are a starting smoke test, not a
representative benchmark. Expand the set
with reviewed, representative data before using it to make model-selection decisions.
Keep reports private if the source or summaries are sensitive.
