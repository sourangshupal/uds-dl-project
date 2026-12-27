# 09 · Operating the Inference Stack from GitHub Actions

**Student edition — start, stop, redeploy, and destroy the SageMaker endpoint + Streamlit UI from GitHub's UI, with short-lived OIDC credentials and no stored AWS keys.** This guide assumes you completed [04-INFERENCE.md](04-INFERENCE.md) once by hand: the serving artifact exists in S3 and you understand what each command does. Here we wrap those same commands in workflows, exactly the way the training pipeline was wrapped on the training branch. Every step ends with a *Verify* block.

> **💰 Cost honesty:** the workflows change *who* presses the button, not the prices — endpoint $0.736/hr while started, UI always on. The nightly auto-stop cron at the end is what actually protects you from a forgotten endpoint; keep it disabled until your demo week is over.

## How it fits together

```mermaid
sequenceDiagram
    autonumber
    participant You as You (github.com UI)
    participant GH as GitHub Actions runner
    participant OIDC as AWS IAM OIDC
    participant AWS as InferenceRole (scoped)
    participant SM as SageMaker / ECS / ECR

    You->>GH: workflow_dispatch "Start inference endpoint"
    GH->>OIDC: AssumeRoleWithWebIdentity (sub: repo:you/repo:ref:refs/heads/<branch>)
    OIDC-->>GH: short-lived credentials
    GH->>AWS: summarizer-endpoint start
    AWS->>SM: create model + config + endpoint
    GH->>SM: invoke smoke test → summary JSON
```

The deploy CLI is env-var configured (`src/summarizer/serving/deploy.py`), so CI needs **no source edits** — only repository variables. The IAM role is scoped to exactly the API calls the CLI makes (see `infra/aws-inference.yaml`); if the workflow tries anything else, AWS denies it.

## Step 0 — Prerequisites

| # | Requirement | Verify |
|---|---|---|
| 1 | You completed 04 once: artifact `model-with-code.tar.gz` in your S3 bucket | `aws s3 ls s3://YOUR-BUCKET/uds-summarizer/serving/` |
| 2 | Your GitHub OIDC subject format (same lesson as the training branch — pre/post July-2026 repos differ) | `gh api "repos/$GH_FULL" --jq '{created_at, owner_id: .owner.id, repo_id: .id}'` |
| 3 | `gh` + `aws` CLIs, repo pushed to **your** GitHub account | `gh auth status && aws sts get-caller-identity` |
| 4 | This branch checked out | `git branch --show-current` |

> Workflows only get a "Run workflow" button when they also exist on the repository's **default branch** (check yours with `gh api repos/$GH_FULL --jq .default_branch` — it is `deployment/aws` for the class repo, not `main`). Either push this branch's `.github/workflows/` to the default branch once, or skip the button and trigger via `gh api …/actions/workflows/<file>.yml/dispatches -f ref=<branch>`.

---

## Step 1 — Deploy the IAM stack

`infra/aws-inference.yaml` creates one thing: an `InferenceRole` (named `uds-summarizer-inference-GitHubRole-…`) that GitHub Actions may assume. It reuses the OIDC provider from the training stack if you have one; otherwise pass the empty default and the stack creates it.

```sh
export AWS_REGION=us-east-1
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export GH_SUBJECT="you@12345678/your-repo@87654321"   # from the July-2026 rule in Step 0 item 2

aws cloudformation validate-template \
  --template-body file://infra/aws-inference.yaml --query 'Description' --output text

aws cloudformation deploy \
  --template-file infra/aws-inference.yaml \
  --stack-name uds-summarizer-inference \
  --parameter-overrides \
      GitHubRepository="$GH_SUBJECT" \
      GitHubBranch="$(git branch --show-current)" \
  --capabilities CAPABILITY_IAM
```

**Verify:**

```sh
INFERENCE_ROLE_ARN=$(aws cloudformation describe-stacks --stack-name uds-summarizer-inference \
  --query "Stacks[0].Outputs[?OutputKey=='GitHubRoleArn'].OutputValue" --output text)
echo "$INFERENCE_ROLE_ARN"
```

---

## Step 2 — Set repository variables

The workflows read **non-secret** configuration from repo variables (nothing here is a secret — OIDC means there are no AWS access keys at all):

```sh
gh variable set INFERENCE_ROLE_ARN --repo "$GH_FULL" --body "$INFERENCE_ROLE_ARN"
gh variable set AWS_ACCOUNT_ID  --repo "$GH_FULL" --body "$AWS_ACCOUNT_ID"
gh variable set AWS_REGION      --repo "$GH_FULL" --body "us-east-1"
# Optional overrides — only if your setup differs from the defaults:
# gh variable set SERVING_MODEL_S3_URI --repo "$GH_FULL" --body "s3://YOUR-BUCKET/uds-summarizer/serving/model-with-code.tar.gz"
# gh variable set SAGEMAKER_DLC_IMAGE  --repo "$GH_FULL" --body "<other-region DLC image>"
```

**Verify:**

```sh
gh variable list --repo "$GH_FULL"   # at minimum: AWS_ACCOUNT_ID, AWS_REGION, INFERENCE_ROLE_ARN
```

---

## Step 3 — Prove OIDC with a canary (before spending anything)

Reuse the canary workflow from the training branch verbatim (`.github/workflows/oidc-canary.yml`, Step 7 of that branch's AWS guide) with one change: `role-to-assume: ${{ vars.INFERENCE_ROLE_ARN }}`. Run it, confirm it prints an assumed-role ARN ending in `uds-summarizer-inference-GitHubRole-…/GitHubActions`.

**If it fails with `AccessDenied` on AssumeRoleWithWebIdentity:** your `GH_SUBJECT` from Step 1 does not match the token's `sub` claim. The canary's `sub` printout is ground truth — update the stack with `aws cloudformation deploy … --parameter-overrides GitHubRepository="<correct-subject>" …` and re-run.

---

## Step 4 — Run the workflows

All four live under **Actions** in your repo and are `workflow_dispatch` only — nothing runs on push.

| Workflow | What it does | Typical duration |
|---|---|---:|
| **Start inference endpoint** | `start` (idempotent) + smoke-test `invoke` that prints a summary | ~8–10 min |
| **Stop inference endpoint** | `stop` + `status` confirmation | <1 min |
| **Deploy inference UI** | docker build (linux/amd64) → push immutable `gh-<sha>` tag → `deploy-ui --image-tag` (keeps the public URL) | ~10–15 min (cold: up to ~45) |
| **Destroy inference stack** | `destroy-all`; requires typing `DESTROY` | ~10–15 min |

```sh
gh workflow run "Start inference endpoint" --repo "$GH_FULL"
gh run watch --repo "$GH_FULL"
gh run view --repo "$GH_FULL" --log   # the smoke-test step prints the summary JSON
```

**Verify each run:**
- *Start:* job ends green and the log contains `"summary"`, `"chunk_count"`, `"generation_seconds"`. Then `uv run summarizer-endpoint status` locally shows `InService`.
- *Stop:* the `Confirm state` step prints `endpoint: None`.
- *Deploy UI:* the final step prints the `https://….ecs.us-east-1.on.aws` URL; `curl` it for HTTP 200. Note the immutable-tag flow sidesteps the Fargate `:latest` caching caveat from [04-INFERENCE.md](04-INFERENCE.md) — every deploy is a fresh tag by construction.
- *Destroy:* the run prints `deleted: …` for every resource; `uv run summarizer-endpoint status` shows all `None`.

---

## Step 5 — Enable the nightly auto-stop (only after your demo week)

The stop workflow ships with a commented-out cron. When the demo week is over, edit `.github/workflows/inference-endpoint-stop.yml`:

```yaml
on:
  workflow_dispatch:
  schedule:
    - cron: "23 2 * * *"    # 02:23 UTC nightly — outside class/demo hours
```

Commit to the branch the role trusts. From then on, a forgotten endpoint never survives the night (~$0.736/hr × forgotten hours ≈ $0). The UI stays up and politely tells visitors the endpoint is stopped.

---

## Step 6 — Cleanup

```sh
# Workflows and variables (GitHub):
gh variable delete INFERENCE_ROLE_ARN --repo "$GH_FULL"
# (delete the other variables and the workflow files if you like)

# IAM stack (AWS):
aws cloudformation delete-stack --stack-name uds-summarizer-inference
aws cloudformation wait stack-delete-complete --stack-name uds-summarizer-inference
```

> Deleting the stack does **not** stop the endpoint — run **Destroy inference stack** (or `uv run summarizer-endpoint destroy-all`) first if the endpoint is still up.

## Cheat sheet

| Value | Where it comes from |
|---|---|
| `GH_SUBJECT` | `gh api repos/…` + the July-2026 format rule (Step 0 item 2) |
| `INFERENCE_ROLE_ARN` | stack output, Step 1 |
| `AWS_ACCOUNT_ID`, `AWS_REGION` | `aws sts get-caller-identity` / your choice of region |
| Env-var reference for the CLI | `src/summarizer/serving/deploy.py` (top of file) |

For errors (OIDC `AccessDenied`, quota, endpoint `Failed`), see [08-TROUBLESHOOTING.md](08-TROUBLESHOOTING.md).
