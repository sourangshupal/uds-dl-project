# Troubleshooting & FAQ

Real issues encountered while building, deploying, and testing this project — and how to resolve them.

### Quick Diagnostic Decision Tree

```mermaid
flowchart TD
    Start["Training or API issue?"] --> Q1{"Loss = 0.0 or<br/>grad_norm = NaN?"}
    Q1 -- Yes --> A1["FP16 overflow → switch to BF16<br/>(Ampere+ GPU)"]
    Q1 -- No --> Q2{"CUDA OutOfMemory?"}
    Q2 -- Yes --> A2["Lower per-device batch_size<br/>keep effective batch = 8"]
    Q2 -- No --> Q3{"Where is it running?"}
    Q3 -- "SageMaker" --> A3["NoRegionError / Secret ARN →<br/>use region us-east-1 & training-* prefix"]
    Q3 -- "Colab MCP" --> A4["403 scope / quota project →<br/>colab --auth oauth2 + enable API"]
    Q3 -- "Local" --> A5[".env ignored? → run from repo root<br/>check WANDB_MODE / HF_TOKEN"]
```

## Training & GPU Issues

### `loss: 0.0`, `grad_norm: nan`, or `eval_loss: nan` on CUDA

- **Cause:** FLAN-T5's normalization/attention layers overflow FP16's narrow dynamic range (`±65,504`).
- **Fix:** Use **BF16** on Ampere or newer GPUs (A100, L4, A10G, H100). `src/summarizer/training/train.py` and the Colab notebook auto-select BF16 when `torch.cuda.is_bf16_supported()` is true. A `NonFiniteLossCallback` halts training on the first non-finite log so corrupted weights are never saved.

### `torch.cuda.OutOfMemoryError` (CUDA OOM)

- **Cause:** Per-device batch size or sequence length exceeds GPU VRAM (common on 16 GB T4 or smaller GPUs).
- **Fix:** Lower `batch_size` in `configs/train.yaml` (e.g. `batch_size: 2`, `gradient_accumulation_steps: 4`) to keep the effective batch size at 8 while using less activation memory. In Colab, Cell 5 defaults to `batch_size=2` on T4.

### Apple Silicon / CPU is very slow

- **Cause:** CPU training is 10–30× slower than GPU training; MPS is faster but still slower than an A10G/L4.
- **Fix:** Run a small smoke subset first (`train: 100` in `configs/data.yaml`), or use [Google Colab](GOOGLE_COLAB.md) / [AWS SageMaker](AWS.md) for full runs.

## Local Environment & Secrets

### `.env` variables are ignored

- **Cause:** `src/summarizer/__init__.py` loads `.env` from the **current working directory** without overriding existing shell environment variables.
- **Fix:** Run commands from the repository root, check for stale exported variables (`env | grep -E 'HF_TOKEN|WANDB|LOGFIRE'`), and restart the process after editing `.env`.

### Hugging Face `401` / `403` or rate-limit errors

- **Fix:** Set `HF_TOKEN` in `.env` (local), GitHub Actions secrets (CI), or AWS Secrets Manager (SageMaker). Verify the token has read access to `google/flan-t5-base` and `abisee/cnn_dailymail`.

### W&B prompts for login or should be disabled

- **Fix:** Set `WANDB_API_KEY` in `.env`, use `WANDB_MODE=offline` for local-only logging, or `WANDB_MODE=disabled` to turn tracking off completely.

## AWS & SageMaker Issues

### `botocore.exceptions.NoRegionError: You must specify a region`

- **Cause:** SageMaker training containers do not automatically set `AWS_REGION` or `AWS_DEFAULT_REGION` for `boto3`.
- **Fix:** Fixed in `secret_bootstrap.py` (falls back to `us-east-1`) and `create_training_request.py` (sets `AWS_DEFAULT_REGION=us-east-1`). Rebuild and publish the ECR image if using an older digest.

### `ValueError: TRAINING_SECRET_ARN must identify the project training secret in us-east-1`

- **Cause:** Older `scripts/create_training_request.py` regexes rejected AWS Secrets Manager's mandatory `-XXXXXX` ARN suffix or hyphens in the secret name.
- **Fix:** Use commit `3099ec7` or later, and ensure the secret name starts with `uds-summarizer/training-` in `us-east-1`.

### GitHub Actions fails at `Submit and monitor training` immediately after submission

- **Cause:** Older `train-aws.yml` used the invalid waiter `aws sagemaker wait training-job-completed`. The GPU job was created, but the runner disconnected.
- **Fix:** Use commit `e461222` or later, which polls `describe-training-job` until `Completed` and fails if the job stops or fails.

### `AccessDenied` when GitHub Actions assumes the AWS role

- **Cause:** GitHub OIDC `sub` claim mismatch (repository renamed or immutable IDs required) or workflow not running on `refs/heads/deployment/aws`.
- **Fix:** Keep `GitHubRepository` in `infra/aws-training.yaml` set to the exact `owner@owner_id/repo@repo_id` format and run workflows on `deployment/aws`.

## Google Colab & Colab MCP Issues

### Colab warns: `Secrets can only be fetched when running from the Colab UI`

- **Cause:** `huggingface_hub` tries to read `HF_TOKEN` from Colab's UI vault when running headlessly.
- **Fix:** Harmless if you pass `token=HF_TOKEN` explicitly or set `os.environ["HF_TOKEN"]` (as the notebook does).

### MCP `403 ACCESS_TOKEN_SCOPE_INSUFFICIENT`

- **Cause:** Plain `gcloud auth application-default login` tokens lack the `https://www.googleapis.com/auth/colaboratory` scope.
- **Fix:** Authenticate via `colab --auth oauth2 sessions` (`google-colab-cli`), which requests the required scope and stores a refreshable token in the Keyring.

### MCP `The colaboratory.googleapis.com API requires a quota project` or `Project not found`

- **Fix:** Re-authenticate with `gcloud auth login`, choose an active project owned by the same Google account, and run `gcloud services enable colaboratory.googleapis.com --project <project-id>`. Pass it as `x-goog-user-project`.

### MCP `ChunkedEncodingError: Response ended prematurely` at ~300 seconds

- **Cause:** The hosted MCP HTTP stream drops long `execute_code` calls around 300s (official cutoff is 600s with `executionId` reattach).
- **Fix:** The Jupyter kernel continues running in the background. Wait and poll with a lightweight `execute_code` call in the same session, or split very long evaluations into smaller batches.
