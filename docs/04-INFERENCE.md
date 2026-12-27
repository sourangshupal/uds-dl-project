# 04 · Inference Deployment Guide (SageMaker Real-Time Endpoint + Streamlit UI)

**Student edition — from a trained `model.tar.gz` to a public summarization web app, step by step, on your own AWS account.** This is the follow-up to the SageMaker training guide: once training has produced a model artifact in S3, this guide serves it behind a GPU endpoint and puts a browser UI in front of it. Every step ends with a *Verify* block so you know it worked before spending money.

> **💰 Cost honesty:** the endpoint costs **$0.736/hour** while it exists (`ml.g4dn.xlarge`, us-east-1 on-demand) and **$0 after you stop it**. The always-on UI service runs roughly **$50–60/month**. A typical demo week (endpoint started a few hours a day, UI always up) costs about **$15–25**. Cleanup commands that take everything to **$0** are in Step 9 — run them when the demo is over.

## Why this design (and not Lambda)

```mermaid
flowchart LR
    subgraph Browser
        U["User<br/>(any device)"]
    end
    subgraph "AWS us-east-1"
        UI["ECS Express Mode<br/>Streamlit container<br/>(public HTTPS URL)"]
        EP["SageMaker real-time endpoint<br/>ml.g4dn.xlarge · FLAN-T5-base<br/>code/inference.py + predictor.py"]
        S3[("S3<br/>model-with-code.tar.gz")]
        IAM["IAM roles<br/>least-privilege"]
        U -->|"HTTPS"| UI
        UI -->|"boto3 invoke_endpoint<br/>(task role: InvokeEndpoint only)"| EP
        EP -->|"download at startup"| S3
        IAM -.-> EP
        IAM -.-> UI
    end
```

- **SageMaker Real-Time Inference, not Lambda:** summarizing a long article takes 1–5+ seconds of GPU generation. Lambda caps execution at 60 s, has no GPU, and 10 GB RAM is tight for a PyTorch model. A real-time endpoint keeps a GPU warm and is billed per second while it exists.
- **Start/stop, not serverless:** the endpoint is created with `start` and deleted with `stop`. Between demos you stop it and pay nothing; the UI stays up and tells visitors how to restart it.
- **ECS Express Mode, not App Runner:** App Runner is closed to new customers (AWS, April 2026). ECS Express Mode is AWS's replacement: one container image, managed HTTPS URL (`*.ecs.us-east-1.on.aws`), no load balancer to manage. Because CloudFormation does not yet support it, the deployment uses the native `CreateExpressGatewayService` API from `src/summarizer/serving/deploy.py`.
- **Code shipped inside the model artifact:** the endpoint loads `code/inference.py` (via `SAGEMAKER_PROGRAM`) which reuses the project's local chunking predictor (`src/summarizer/inference/predictor.py`). One artifact = model + serving code.
- **Least privilege throughout:** the endpoint role can read exactly one S3 object and pull exactly one DLC image; the UI task role can invoke exactly one endpoint ARN; nothing else.

## What you will build

```mermaid
sequenceDiagram
    autonumber
    participant You as You (uv / docker)
    participant CLI as summarizer-endpoint CLI
    participant IAM as AWS IAM
    participant SM as SageMaker
    participant ECR as Amazon ECR
    participant ECS as ECS Express Mode
    participant S3 as Amazon S3

    You->>S3: Package: training model.tar.gz + code/ → model-with-code.tar.gz
    You->>CLI: summarizer-endpoint start
    CLI->>IAM: Create execution role (scoped to one S3 object + DLC)
    CLI->>SM: create_model (DLC image + artifact + SAGEMAKER_PROGRAM)
    CLI->>SM: create_endpoint_config (ml.g4dn.xlarge × 1)
    CLI->>SM: create_endpoint → InService (~6–8 min)
    You->>ECR: docker build + push UI image (linux/amd64)
    You->>CLI: summarizer-endpoint deploy-ui
    CLI->>IAM: Create execution/task/infrastructure roles
    CLI->>ECS: create_express_gateway_service → public HTTPS URL
    Note over You,ECS: Browser → UI → invoke_endpoint → summary JSON
```

---

## Step 0 — Prerequisites checklist

| # | Requirement | How to get it | Verify locally |
|---|---|---|---|
| 1 | AWS account + CLI configured | `aws configure` (region `us-east-1`) | `aws sts get-caller-identity` |
| 2 | `ml.g4dn.xlarge` endpoint quota ≥ 1 | Console → Service Quotas → SageMaker → "ml.g4dn.xlarge for endpoint usage" | `aws service-quotas list-service-quotas --service-code sagemaker --region us-east-1 --query 'Quotas[?contains(QuotaName, `g4dn.xlarge`) && contains(QuotaName, `endpoint`)]'` |
| 3 | This repo, env ready | see [02-LOCAL_SETUP.md](02-LOCAL_SETUP.md) | `uv sync --locked --extra dev` |
| 4 | A trained `model.tar.gz` in S3 | from the training branch's SageMaker job, or upload a locally trained one | `aws s3 ls s3://YOUR-BUCKET/.../model.tar.gz` |
| 5 | Docker (UI step only) | Docker Desktop / colima | `docker version` |
| 6 | IAM rights to create roles + SageMaker + ECS | sandbox `AdministratorAccess` is fine for class; delete after | (covered by Step 2) |

> The submitting identity needs `iam:CreateRole/PutRolePolicy/AttachRolePolicy/PassRole`, SageMaker `Create/Describe/Delete*` for models/configs/endpoints, ECS Express Gateway `Create/Describe/Delete`, and ECR `CreateRepository/Push`. On a shared account, ask your admin for those instead of admin.

---

## Step 1 — Point the code at YOUR account

Every account-level value in the deployment module is an environment variable with a default (see the top of `src/summarizer/serving/deploy.py`). Export yours before running — nothing to edit:

```sh
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export SAGEMAKER_REGION=us-east-1          # must match everywhere
# Defaults derive the rest: MODEL_S3_URI becomes
# s3://sagemaker-$SAGEMAKER_REGION-$AWS_ACCOUNT_ID/uds-summarizer/serving/model-with-code.tar.gz
# Override only if your setup differs:
# export SAGEMAKER_SERVING_BUCKET=your-bucket
# export SERVING_MODEL_S3_URI=s3://your-bucket/path/model-with-code.tar.gz
# export SAGEMAKER_DLC_IMAGE=...           # only for another region/DLC version
```

In GitHub Actions the same values come from repository variables — see [09-GITHUB_ACTIONS.md](09-GITHUB_ACTIONS.md).

**Verify:**

```sh
uv run python -c "from summarizer.serving import deploy; print(deploy.ACCOUNT_ID, deploy.MODEL_S3_URI)"
# Both must show YOUR account id, not the original account's
```

---

## Step 2 — Build the serving artifact (model + code in one tar)

The endpoint needs a single tarball containing the trained model **plus** the serving code. `scripts/package_serving_artifact.sh` downloads a training output, injects `code/inference.py` and `code/predictor.py`, and re-uploads:

```sh
scripts/package_serving_artifact.sh \
  s3://YOUR-BUCKET/uds-summarizer/jobs/<run>/output/<run>/output/model.tar.gz \
  s3://YOUR-BUCKET/uds-summarizer/serving/model-with-code.tar.gz
```

**Verify:**

```sh
aws s3 ls s3://YOUR-BUCKET/uds-summarizer/serving/model-with-code.tar.gz
# Download and confirm the code/ directory is inside:
aws s3 cp s3://YOUR-BUCKET/uds-summarizer/serving/model-with-code.tar.gz /tmp/m.tar.gz \
  && tar -tzf /tmp/m.tar.gz | grep code/
# Expected: code/inference.py and code/predictor.py listed
```

> If you edit `src/summarizer/serving/inference.py` or `src/summarizer/inference/predictor.py` later, re-run this step — the endpoint only ever sees the packaged copies.

---

## Step 3 — Create the endpoint

One command creates the IAM role, the SageMaker model, the endpoint config (`ml.g4dn.xlarge`, 1 instance), and the endpoint itself, then waits for `InService`:

```sh
uv run summarizer-endpoint start    # ~6–8 minutes
```

**Verify:**

```sh
uv run summarizer-endpoint status
# endpoint: InService
# model_s3_uri: s3://YOUR-BUCKET/uds-summarizer/serving/model-with-code.tar.gz
# instance_type: ml.g4dn.xlarge
```

**If it fails with `ResourceLimitExceeded`:** request the `ml.g4dn.xlarge` endpoint quota increase in Service Quotas (Step 0, item 2) — approval can take hours to days.

**If the endpoint goes to `Failed`:** check CloudWatch `/aws/sagemaker/Endpoints/uds-summarizer-endpoint` logs; the usual causes are a wrong S3 URI (role can't read the artifact) or an amd64/arm64 image mismatch.

---

## Step 4 — Invoke from the CLI

```sh
uv run summarizer-endpoint invoke --text-file article.txt
# or: --text "A short article goes here."
```

**Verify** — the output looks like:

```json
{
  "summary": "Amazon Web Services opens a new cloud region in Spain. ...",
  "input_tokens": 145,
  "chunk_count": 1,
  "generation_seconds": 1.36
}
```

Long articles are split into ≤512-token chunks, summarized independently, and concatenated (the same chunking as local inference). Inputs are capped at 100,000 characters and 256 chunks. `chunk_count: 1` with a short article should return in ~1–2 s; a 1,800-token article takes ~5 s over 4 chunks.

> The endpoint has **no public URL** — invokes are IAM-authenticated boto3 calls. The UI in the next step is the public front door.

---

## Step 5 — Deploy the Streamlit UI

**5.1 Create the ECR repository and get the build/push commands:**

```sh
uv run summarizer-endpoint deploy-ui
# Prints the exact docker build / login / push commands for YOUR account
```

**5.2 Build and push the image** (copy the printed commands; the `--platform linux/amd64` flag is required — Fargate runs amd64):

```sh
docker build --platform linux/amd64 -f docker/Dockerfile.ui \
  -t <acct>.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-ui:v1-amd64 .
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <acct>.dkr.ecr.us-east-1.amazonaws.com
docker push <acct>.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-ui:v1-amd64
```

**5.3 Create the Express Mode service from the pushed image:**

```sh
uv run summarizer-endpoint deploy-ui --image-tag v1-amd64
# Waits for ACTIVE, then prints the https://....ecs.us-east-1.on.aws URL
```

`deploy-ui` ensures three IAM roles (task execution role with the managed `AmazonECSTaskExecutionRolePolicy`, a task role scoped to `sagemaker:InvokeEndpoint`/`DescribeEndpoint` on this one endpoint ARN, and an infrastructure role with `AmazonECSInfrastructureRoleforExpressGatewayServices`), creates the service (256 CPU / 512 MB, port 8501), and polls until the public URL exists (up to ~45 min on a cold account; typically a few minutes).

**Verify:**

```sh
curl -sS -o /dev/null -w "%{http_code}\n" https://YOUR-URL.ecs.us-east-1.on.aws
# Expected: 200
```

> **Image-tag caveat:** Fargate caches images by tag. Never "update" by re-pushing `:latest` — push a **new** immutable tag (`v2-amd64`) and run `deploy-ui --image-tag v2-amd64`. The service updates in place and keeps the same URL.
>
> **macOS DNS caveat:** if `curl` reports "Could not resolve host" right after creation, your local resolver cached the negative lookup. Check with `nslookup <host> 1.1.1.1` (the name resolves fine from public DNS) and flush with `sudo killall -HUP mDNSResponder`.

---

## Step 6 — Test end to end in the browser

1. Open the URL printed in Step 5.3 — you should see the **News Summarizer** page with a text box.
2. Paste any news article and click **Summarize**.
3. Expect a summary plus a caption like `1 chunk(s) · 145 input tokens · 1.36s generation`.

**While testing, check for:** (1) facts in the summary that appear only in the article — not invented, (2) numbers preserved exactly, (3) no repeated sentences across chunks on long inputs.

**If the UI shows "The summarizer endpoint is stopped":** start it (`uv run summarizer-endpoint start`, ~6–8 min) and retry. If the browser shows a different error while the endpoint is up, check the ECS logs: CloudWatch → `/aws/ecs/default/uds-summarizer-ui-*` log groups.

---

## Step 7 — Billing control between demos

```sh
uv run summarizer-endpoint stop      # delete endpoint; $0.736/hr stops immediately
uv run summarizer-endpoint status    # endpoint: None
uv run summarizer-endpoint start     # bring it back (~6–8 min) for the next demo
```

The UI service stays up and shows visitors a friendly "endpoint is stopped" message with the start instructions — a stopped endpoint costs nothing, and the UI only costs its always-on service fee.

| Resource | While running | While stopped |
|---|---:|---:|
| SageMaker endpoint `ml.g4dn.xlarge` | $0.736/hr | $0 (deleted) |
| ECS Express Mode UI | ~$50–60/mo | scale service to 0 tasks to stop Fargate charges (CLI does not manage this) |
| S3 artifact | pennies/GB-month | same (leave it; needed for restart) |
| ECR UI image | pennies/GB-month | same |

> Runtime caps are not budget caps. Set a Billing → Budgets alert (e.g. $5/month with email notification) so a forgotten `start` cannot surprise you.

---

## Step 8 — Cleanup after the class (`destroy-all`)

```sh
uv run summarizer-endpoint destroy-all
```

This deletes, waiting for each asynchronous deletion in turn (~10–15 min total): the UI express service, the endpoint, the endpoint config, the model, the endpoint IAM role, all five UI IAM roles, and the ECR repository (`force=True` even removes pushed images). **S3 artifacts stay** — delete them separately if you want zero storage cost:

```sh
aws s3 rm s3://YOUR-BUCKET/uds-summarizer/serving/ --recursive
```

**Verify nothing is left billing you:**

```sh
uv run summarizer-endpoint status
# endpoint: None · model_s3_uri: None · instance_type: None

aws ecs describe-express-gateway-service \
  --service-arn arn:aws:ecs:us-east-1:<acct>:service/default/uds-summarizer-ui 2>&1 \
  | grep -i "ResourceNotFound"
```

---

## Part 2 — Operating the stack from GitHub Actions (Steps 9–15)

Once Steps 0–8 work by hand, we wrap the same commands in workflows: same OIDC trust model as the training branch, short-lived credentials, no stored AWS keys. Students follow these steps in parallel after a short break.

### Step 9 — Prerequisites for the Actions path

| # | Requirement | Verify |
|---|---|---|
| 1 | Steps 0–8 done once: the serving artifact is in S3 and the CLI stack works | `uv run summarizer-endpoint status` |
| 2 | Your GitHub OIDC subject format (pre/post July-2026 repos differ — same lesson as the training branch) | `gh api "repos/$GH_FULL" --jq '{created_at, owner_id: .owner.id, repo_id: .id}'` |
| 3 | `gh` + `aws` CLIs | `gh auth status && aws sts get-caller-identity` |
| 4 | The workflow files exist on the repo's **default branch** (`gh api repos/$GH_FULL --jq .default_branch` — the class repo uses `deployment/aws`). They are already there; if you fork, push `.github/workflows/` to your default branch once | `gh api repos/$GH_FULL/actions/workflows --jq '.workflows[].name'` |

### Step 10 — Deploy the IAM stack

`infra/aws-inference.yaml` creates one thing: a `GitHubRole` that only your repo+branch may assume, scoped to exactly the API calls the CLI makes. It reuses the OIDC provider from the training stack if you have one (pass its ARN), otherwise it creates one.

```sh
export AWS_REGION=us-east-1
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
# Repos created after 2026-07-15 use the immutable-ID subject format:
export GH_SUBJECT="you@<owner_id>/your-repo@<repo_id>"   # from Step 9 item 2

aws cloudformation validate-template \
  --template-body file://infra/aws-inference.yaml --query 'Description' --output text

aws cloudformation deploy \
  --template-file infra/aws-inference.yaml \
  --stack-name uds-summarizer-inference \
  --parameter-overrides \
      GitHubRepository="$GH_SUBJECT" \
      GitHubBranch="$(git branch --show-current)" \
      GitHubOIDCProviderArn="" \
  --capabilities CAPABILITY_IAM
```

**Verify:**

```sh
INFERENCE_ROLE_ARN=$(aws cloudformation describe-stacks --stack-name uds-summarizer-inference \
  --query "Stacks[0].Outputs[?OutputKey=='GitHubRoleArn'].OutputValue" --output text)
echo "$INFERENCE_ROLE_ARN"
```

### Step 11 — Set repository variables

Nothing here is a secret — OIDC means there are no AWS access keys at all:

```sh
gh variable set INFERENCE_ROLE_ARN --repo "$GH_FULL" --body "$INFERENCE_ROLE_ARN"
gh variable set AWS_ACCOUNT_ID --repo "$GH_FULL" --body "$AWS_ACCOUNT_ID"
gh variable set AWS_REGION     --repo "$GH_FULL" --body "us-east-1"
```

**Verify:** `gh variable list --repo "$GH_FULL"` shows all three.

### Step 12 — Prove OIDC with a canary (before anything billable)

Run `OIDC canary (inference)` from the Actions tab (or `gh workflow run "OIDC canary (inference)" --ref "$(git branch --show-current)"`). It prints the assumed-role ARN and your token's real `sub` claim.

**If it fails with `AccessDenied` on AssumeRoleWithWebIdentity:** your `GH_SUBJECT` is wrong. The canary's `sub` printout is ground truth — redeploy the stack with the corrected `GitHubRepository` override and re-run.

### Step 13 — Run the four workflows

All are `workflow_dispatch` only — nothing auto-runs on push. In the Actions tab, always pick **this branch** (`sourangshupal/sagemaker-inference-deployment`) in the branch dropdown so the class code executes.

| Workflow | What it does | Typical duration |
|---|---|---:|
| **Start inference endpoint** | idempotent `start` + smoke-test invoke printing a summary | ~8–10 min (or ~1 min if already up) |
| **Stop inference endpoint** | `stop` + `status` confirmation (`endpoint: None`) | <1 min |
| **Deploy inference UI** | amd64 build → push immutable `gh-<sha>` tag → `deploy-ui --image-tag` (URL unchanged) | ~10–15 min |
| **Destroy inference stack** | `destroy-all`, gated on typing `DESTROY` | ~10–15 min |

**Demo order that works well:** Stop → refresh the browser (UI shows "endpoint is stopped") → Start → browser test → show the Destroy gate without running it (run it only when the demo week is truly over).

### Step 14 — Enable the nightly auto-stop (only after the demo week)

The stop workflow ships with a commented-out cron. When the demo week is over, uncomment it in `.github/workflows/inference-endpoint-stop.yml`:

```yaml
on:
  workflow_dispatch:
  schedule:
    - cron: "23 2 * * *"    # 02:23 UTC nightly — outside class/demo hours
```

From then on, a forgotten endpoint never survives the night.

### Step 15 — Cleanup (Actions path)

```sh
gh variable delete INFERENCE_ROLE_ARN --repo "$GH_FULL"
aws cloudformation delete-stack --stack-name uds-summarizer-inference
aws cloudformation wait stack-delete-complete --stack-name uds-summarizer-inference
```

> Deleting the stack does **not** stop the endpoint — run **Destroy inference stack** (or `uv run summarizer-endpoint destroy-all`) first if it is still up.

---

For common errors (quota, IAM, tag caching, DNS), see [08-TROUBLESHOOTING.md](08-TROUBLESHOOTING.md).

## Cheat sheet — every value in one place

| Value | Where it comes from |
|---|---|
| `ACCOUNT_ID` / `AWS_REGION` | `aws sts get-caller-identity` / your choice (Step 1) |
| Source `model.tar.gz` S3 URI | your training job's `ModelArtifacts.S3ModelArtifacts` (Step 2) |
| `model-with-code.tar.gz` S3 URI | your choice — must match `SERVING_MODEL_S3_URI` (Step 1) |
| Endpoint / model / config / role names | env vars at the top of `src/summarizer/serving/deploy.py` |
| UI image tag | fresh immutable tag per build (Step 5) |
| Public UI URL | printed by `deploy-ui`; stable across image updates |
| `GH_SUBJECT` | `gh api repos/…` + the July-2026 format rule (Step 9) |
| `INFERENCE_ROLE_ARN` | stack output, Step 10 |
| Repo variables | Step 11 |

For the training side that produces the source artifact, see [03-SAGEMAKER.md](03-SAGEMAKER.md). For the pipeline design the serving code reuses, see [01-PROJECT.md](01-PROJECT.md). The GitHub Actions deep-dive has been merged into this guide — [09-GITHUB_ACTIONS.md](09-GITHUB_ACTIONS.md) is now just a pointer to Steps 9–15.
