# Inference Deployment Guide (SageMaker Real-Time Endpoint + Streamlit UI)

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
| 3 | This repo, env ready | see `docs/local-development.md` | `uv sync --locked --extra dev` |
| 4 | A trained `model.tar.gz` in S3 | from the training branch's SageMaker job, or upload a locally trained one | `aws s3 ls s3://YOUR-BUCKET/.../model.tar.gz` |
| 5 | Docker (UI step only) | Docker Desktop / colima | `docker version` |
| 6 | IAM rights to create roles + SageMaker + ECS | sandbox `AdministratorAccess` is fine for class; delete after | (covered by Step 2) |

> The submitting identity needs `iam:CreateRole/PutRolePolicy/AttachRolePolicy/PassRole`, SageMaker `Create/Describe/Delete*` for models/configs/endpoints, ECS Express Gateway `Create/Describe/Delete`, and ECR `CreateRepository/Push`. On a shared account, ask your admin for those instead of admin.

---

## Step 1 — Point the code at YOUR account

The deployment module pins account-level constants at the top of `src/summarizer/serving/deploy.py` (lines 11–44). **Edit them before running on your own account:**

| Constant | What to change it to |
|---|---|
| `REGION` | your region (must match everywhere, e.g. `us-east-1`) |
| `ACCOUNT_ID` | your 12-digit account id from `aws sts get-caller-identity` |
| `MODEL_S3_URI` / `MODEL_S3_ARN` | the bucket/object you will create in Step 2 |
| `DLC_IMAGE` / `DLC_REPO_ARN` | only if you change region or DLC version |

**Verify:**

```sh
grep -n 'REGION\|ACCOUNT_ID' src/summarizer/serving/deploy.py | head -5
# Every value above must be YOURS, not the original account's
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
2. Paste any news article (sample inputs are in the class materials / `docs/sagemaker.md` flow) and click **Summarize**.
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

## Troubleshooting quick reference

| Symptom | Cause | Fix |
|---|---|---|
| `start` → `ResourceLimitExceeded` | No g4dn.xlarge endpoint quota | Service Quotas increase request (do it early) |
| Endpoint `Failed` | Role can't read S3 artifact, or wrong image arch | Check CloudWatch endpoint logs; re-verify Step 1 constants |
| `AccessDenied` on role create | IAM user lacks `iam:CreateRole`/`PassRole` | Scope policy per Step 0 note |
| `AccessDenied` on ECR pull at startup | `ecr:GetAuthorizationToken` must be on `*` | Already in the CLI's policy — if you hand-rolled a role, repo-scoping this action fails (implicit deny) |
| UI serves old code after push | Fargate tag caching | New immutable tag + `deploy-ui --image-tag <new>` |
| "Could not resolve host" on fresh URL | macOS negative-DNS caching | `nslookup <host> 1.1.1.1`; `sudo killall -HUP mDNSResponder` |
| UI error while endpoint is up | Task role / app issue | CloudWatch `/aws/ecs/default/uds-summarizer-ui-*` logs first |

## Cheat sheet — every value in one place

| Value | Where it comes from |
|---|---|
| `ACCOUNT_ID` | `aws sts get-caller-identity` (Step 1) |
| Source `model.tar.gz` S3 URI | your training job's `ModelArtifacts.S3ModelArtifacts` (Step 2) |
| `model-with-code.tar.gz` S3 URI | your choice — must match `MODEL_S3_URI` in `deploy.py` |
| Endpoint name / config / model | constants in `src/summarizer/serving/deploy.py` |
| UI image tag | you choose a fresh immutable tag per build (Step 5) |
| Public UI URL | printed by `deploy-ui`; stable across image updates |

For the training side that produces the source artifact, see the SageMaker training guide from the class (`docs/sagemaker.md` on this branch covers the submission flow; the full step-by-step is the training branch's AWS doc). For local inference behavior the serving code reuses, see `docs/architecture.md`.
