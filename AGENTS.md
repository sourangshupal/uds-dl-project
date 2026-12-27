# Agent handoff: local-first news summarizer

This file is persistent project context for coding agents. Inspect the current tree,
`git status`, and relevant documentation before acting; this handoff records a snapshot,
not a substitute for current evidence. Preserve existing user changes. Do not print,
commit, or ask the user to paste credentials into chat.

## Project and user intent

The project fine-tunes a Hugging Face sequence-to-sequence model on CNN/DailyMail,
evaluates summaries, serves a FastAPI endpoint, and supports optional SageMaker
training. The user wants a working local workflow, experiment tracking, Logfire
observability, reproducibility, and meaningful summary-quality review. They use a
Hugging Face token for Hugging Face access and prefer to configure secrets in `.env`.
They also want enough information in this file to switch coding agents without losing
context. Update this file when significant architecture, commands, or status change;
keep dated observations distinct from verified current state.

## Git and branch snapshot (2026-12-09)

- Repository: `https://github.com/sourangshupal/uds-dl-project.git`.
- Current branch when written: `sourangshupal/analyze-repo-branches-summary`.
- Local `main`, current branch, and `origin/main` pointed to commit `681d4f4`
  (`Build local-first summarization pipeline`); a direct remote branch listing at the
  time showed only `main`. Recheck the remote rather than assuming that remains true.
- `main` was checked out in another worktree at `/Users/sourangshupal/Downloads/uds-dl-project`.
- Most work described below, including this handoff, was **uncommitted or untracked**
  on the current branch when written. It is not present in `main` at `681d4f4` and
  does not automatically travel to another checkout or branch. Do not discard it.
- `data/`, `artifacts/`, `.venv/`, `.env`, and W&B run files are Git-ignored and
  machine-local. A new checkout will not contain the trained model, data, or reports.

## Architecture and source map

- `src/summarizer/__init__.py` loads `.env` from the **current working directory**
  before Hugging Face imports; existing environment variables take precedence.
- `configs/data.yaml`: `abisee/cnn_dailymail`, config `3.0.0`, revision `96df5e6`,
  seed 42, default subsets 1,000 train / 100 validation / 100 test. Ingestion
  downloads the complete dataset before selecting a subset.
- `src/summarizer/data/{ingest,prepare,validate}.py`: download, validate nonempty
  article/highlights, seeded shuffle, select, and save Hugging Face DatasetDicts.
  This package was missing from the original commit and was added in this worktree.
- `configs/train.yaml`, `src/summarizer/training/train.py`: FLAN-T5-base, revision
  `7bcac572ce56db69c1ea7c8af255c5d7c9672fc2`, one epoch, batch size 1, gradient
  accumulation 8, learning rate 5e-5, 512 input / 128 target tokens. Training
  truncates long inputs, saves model/tokenizer and run metadata, and supports resume.
- `src/summarizer/inference/{api,predictor,schemas}.py`: FastAPI `GET /health` and
  `POST /summarize`; CUDA, then Apple MPS, then CPU. Long input is split into chunks,
  each summarized independently, then concatenated. Requests have a 100,000-character
  limit and inference rejects more than 256 chunks. Inference chunking differs from
  training truncation and may generate repetitive or unsupported claims.
- `src/summarizer/training/metrics.py`: held-out ROUGE, prediction/reference records,
  generation time, chunks and CUDA peak memory. Reports contain sensitive text.
- `src/summarizer/training/quality.py` and `configs/quality_cases.jsonl`: three
  synthetic cases, repeated-trigram and source-number flags, plus human-review fields.
  Heuristics do **not** establish factuality; the review set is not representative.
- `src/summarizer/observability.py`: Logfire is opt-in using `LOGFIRE_TOKEN`, with
  FastAPI request tracing, job spans and selected structured events. Request arguments,
  validation values and headers are deliberately excluded. Third-party logs, errors,
  URL metadata, SDK settings and local files still require privacy review.
- `src/summarizer/training/tracking.py`: W&B is enabled with `WANDB_API_KEY` or
  `WANDB_MODE=offline`, and disabled with `WANDB_MODE=disabled`. Hugging Face Trainer
  reports numeric training metrics; evaluation and quality jobs use separate W&B runs.
  Previous runs are not automatically imported and account upload was not verified.
- `src/summarizer/cloud/submit_job.py` and `training/sagemaker.py`: capped,
  single-instance managed training; submission is a dry run unless `--submit` is set.
  The caller's `.env` tokens are not automatically passed to the remote training job.
- `dvc.yaml`: ingest → prepare → train → evaluation and quality. No remote is configured.
  Stages have persistent outputs, but reruns may still modify them. The prior training
  predates this DVC configuration; do not represent it as a DVC-recorded experiment.
- `docker/`: training and inference Dockerfiles; see `docs/02-LOCAL_SETUP.md` and
  `docs/03-SAGEMAKER.md`. `.env`, datasets and artifacts are excluded from build context.
- Further details: `docs/01-PROJECT.md`, `docs/05-evaluation.md`,
  `docs/06-experiments.md`, `docs/07-observability.md`, and `docs/03-SAGEMAKER.md`.
  The docs are a numbered teaching sequence; `docs/README.md` is the index.

## Environment and credentials

Requires Python 3.12 and `uv`. The local environment was created as `.venv` with
Python 3.12.9. `uv.lock` tracks dependencies. From the repository root:

```sh
uv sync --locked --extra dev
source .venv/bin/activate
```

For a new environment, copy `.env.example` to `.env` only if `.env` does not exist;
do not overwrite user secrets. Supported entries include:

```dotenv
HF_TOKEN=your_hugging_face_token
LOGFIRE_TOKEN=your_logfire_write_token
WANDB_API_KEY=your_wandb_api_key
WANDB_PROJECT=uds-summarizer
# WANDB_ENTITY=your_team
# WANDB_MODE=offline
```

These are separate services and require separate credentials. `HF_TOKEN` is for
Hugging Face, not W&B or Logfire. AWS uses an AWS profile or IAM role, not HF_TOKEN.
Do not display the contents of `.env`; do not embed secrets in DVC files, model
metadata, logs, source, shell history, Docker images, or printed SageMaker requests.
The `.env` file is not automatically copied into containers or remote jobs.

## Commands

Run these from the repository root. Large downloads, training, and full evaluation
are time-consuming and write local artifacts; avoid rerunning them unnecessarily.

```sh
# Tests and lock validation
uv run --extra dev pytest -q
uv lock --check

# Dataset, training, and the full held-out evaluation
uv run summarizer-ingest
uv run summarizer-prepare
uv run summarizer-train
uv run summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json

# Faster one-example metrics smoke test and curated quality review
uv run summarizer-evaluate --model artifacts/models/latest --limit 1 --output artifacts/evaluations/finetuned-smoke.json
uv run summarizer-quality

# Run inference
uv run summarizer-serve
curl http://localhost:8000/health
curl -X POST http://localhost:8000/summarize -H 'Content-Type: application/json' -d '{"text":"A news article goes here."}'

# SageMaker real-time inference endpoint (on-demand; see docs/04-INFERENCE.md)
uv run summarizer-endpoint start    # ~6-8 min; idempotent, recreates on artifact/image change
uv run summarizer-endpoint status
uv run summarizer-endpoint invoke --text-file article.txt
uv run summarizer-endpoint stop     # billing off-switch; deletes only the endpoint
uv run summarizer-endpoint destroy-all   # delete every resource this stack created

# Streamlit UI on ECS Express Mode (App Runner is closed to new customers;
# deploy-ui prints the docker build/push commands it needs)
uv run summarizer-endpoint deploy-ui

# Inspect DVC without training; reproduction can trigger the whole pipeline
uv run dvc dag
uv run dvc repro --dry
uv run dvc repro
uv run dvc exp run
```

For SageMaker's required image, role, S3 data/output/checkpoint arguments and dry-run
example, see `docs/03-SAGEMAKER.md`; `--submit` creates a billable external job.
For Docker build/run commands, see `docs/02-LOCAL_SETUP.md`.

## Local results and verification (2026-12-09)

These are historical measurements for this particular machine and model, not a
guarantee about the current checkout or future runs:

- The full raw dataset and prepared 1,000/100/100 subsets were downloaded locally.
  Full raw data was approximately 1.3 GB. Full training used Apple MPS: 125 optimizer
  steps, 812.1 s, mean training loss 1.9896, validation loss 1.6424. The model was
  saved to `artifacts/models/latest`, with checkpoints 100 and 125.
- Full test evaluation: 100 examples, none skipped, ROUGE-1 0.344615, ROUGE-2
  0.148999, ROUGE-L 0.228830, ROUGE-Lsum 0.287906; total 658.17 s, mean generation
  6.575 s per article, median 5.415 s, 221 total chunks. Results are in
  `artifacts/evaluations/finetuned.json` if local artifacts remain available. Base
  model evaluation covered only one example and is not a sound comparison.
- A real default API request using the fine-tuned model returned HTTP 200. The base
  model produced an unsupported location in a different example. ROUGE cannot verify
  factuality.
- The curated review produced `artifacts/evaluations/quality-review.json`; the
  separately annotated `quality-human-reviewed.json` documented that the model
  assigned a candidate 57 votes instead of 63 and omitted uncertainty in a medical
  case. The numeric heuristic missed the incorrect assignment. These ignored files
  are local, not Git-persisted.
- Eleven tests passed after the integration changes. DVC DAG and dry-run validation,
  an offline one-step W&B Trainer run, offline real-model W&B evaluation, and an
  in-memory Logfire FastAPI span/privacy check succeeded. Live W&B and Logfire export
  were not verified because no service tokens were provided in the session.
- Docker CLI was installed but its daemon was unavailable, so image build/run was
  not verified. No SageMaker job or endpoint was submitted or deployed.

## Deployment status (2026-12-25)

Live AWS stack, all managed by `uv run summarizer-endpoint` (see `docs/04-INFERENCE.md`).
The same lifecycle is exposed as GitHub Actions + OIDC workflows (no stored keys):
`infra/aws-inference.yaml` creates a scoped `GitHubRole`; `.github/workflows/`
holds dispatch-only start / stop / deploy-ui / destroy-all workflows (nightly
stop cron ships commented out until the demo week ends). Configuration is via
environment variables with the deployed values as defaults (`AWS_ACCOUNT_ID`,
`SAGEMAKER_REGION`, `SERVING_MODEL_S3_URI`, `SAGEMAKER_DLC_IMAGE`, …) — full guide: `docs/04-INFERENCE.md` Part 2 (Steps 9–15);
`docs/09-GITHUB_ACTIONS.md` is a pointer stub. Workflow files must exist on the
repo default branch (`deployment/aws`) to be dispatchable; runs use this branch's
code via `--ref sourangshupal/sagemaker-inference-deployment`.

- SageMaker real-time endpoint `uds-summarizer-endpoint` on `ml.g4dn.xlarge`
  (us-east-1, on-demand ~$0.736/hr only while started). Serves
  `s3://sagemaker-us-east-1-685057748560/uds-summarizer/serving/model-with-code.tar.gz`
  (FLAN-T5-base + tokenizer + `code/inference.py` + `code/predictor.py`) on the
  Hugging Face PyTorch inference DLC (transformers pinned to the local major).
  Measured: 1,815-token article → 4 chunks, 5.35 s generation. Verified invoke,
  start/stop, and idempotent recreate (model/Image changes force recreation;
  async deletion is awaited).
- Streamlit UI on ECS Express Mode (App Runner is closed to new customer
  accounts since 2026-04-30; ECS Express is AWS's replacement):
  `https://ud-58be65615b3d4b53b0c538bd65039b4f.ecs.us-east-1.on.aws` — ECR image
  `uds-summarizer-ui`, task role scoped to `sagemaker:InvokeEndpoint` on this
  endpoint only. Runs ~$50-60/month while active (1 vCPU/2 GB Fargate task +
  shared ALB); `destroy-all` removes it.
- Full teardown: `uv run summarizer-endpoint destroy-all` (endpoint, config,
  model, all IAM roles, ECR repo, Express service). S3 training artifacts are
  preserved; `model-with-code.tar.gz` is safe to delete after teardown.
- Live Logfire/W&B remain unverified (no tokens configured in this session).

## Open work and cautions

- Once the user configures credentials, verify live Logfire and W&B delivery without
  reading or exposing secret values. Avoid publishing or transmitting data beyond the
  user-authorized service and scope. Review W&B and Logfire metadata settings.
- Git-track the DVC configuration and source before relying on Git-based DVC
  experiments. Configure a suitable DVC remote and permissions if shared artifact
  persistence is desired. The first real reproduction creates `dvc.lock` and may
  download and retrain; the earlier dry run did not create a recorded pipeline run.
- Improve factuality and repetition evaluation with a larger, reviewed and
  representative set. The current three cases and simple flags are a smoke test.
- `docs/07-observability.md` documents known telemetry privacy boundaries. The app's
  `.env` lookup depends on the working directory; verify this when using other
  launchers, containers or cloud jobs.
- Actual source and reports take precedence if this handoff becomes stale. Avoid
  assuming availability of ignored local artifacts or relying on historical metrics
  as a fresh benchmark.
