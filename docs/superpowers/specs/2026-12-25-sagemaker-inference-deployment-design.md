# SageMaker inference endpoint + Streamlit UI deployment — design

Date: 2026-12-25
Status: approved (design discussed and agreed in chat), pending implementation

## Goal

Serve the fine-tuned FLAN-T5-base summarizer as an on-demand SageMaker real-time
inference endpoint, with a Streamlit demo UI on AWS App Runner. Usage pattern:
20–30 inferences over ~1 week, then a full teardown. Billing requirement: the
endpoint must cost ~$0 whenever it is not actively being used.

## Decisions locked in

- Endpoint billing mode: **start/stop scripts** (real-time endpoint deleted when
  idle, not serverless inference). Serverless inference was rejected because its
  60-second per-invocation cap would time out on long multi-chunk articles.
- Instance: **ml.g4dn.xlarge**, 1 instance, on-demand, us-east-1
  (~$0.736/hr while the endpoint exists, $0 when deleted).
- Model artifact: latest training run
  `s3://sagemaker-us-east-1-685057748560/uds-summarizer/jobs/uds-50587752661-1/output/uds-50587752661-1/output/model.tar.gz`
  (~920 MB, 2026-12-20). Placeholder — user is verifying run selection; the S3
  path is the single point to swap.
- IAM execution role: created by us, least-privilege.
- Streamlit hosting: **App Runner from an ECR image** (avoids GitHub-connection
  console setup; keeps all deploy steps in CLI/scripts).
- Model serving container: AWS prebuilt PyTorch inference DLC, no custom model
  image to build or push for the endpoint itself.

## Architecture

```
Browser → Streamlit UI (App Runner, ECR image)
            │ boto3 invoke_endpoint (IAM instance role, SigV4)
            ▼
          SageMaker real-time endpoint  (ml.g4dn.xlarge, created on demand)
            │ PyTorch DLC + inference.py (chunked summarization)
            ▼
          model.tar.gz in S3 (FLAN-T5-base + tokenizer + run_metadata.json)

Local CLI (uv run summarizer-endpoint invoke …) → same endpoint, for testing
```

The endpoint has no public HTTP surface; all invokes are IAM-authenticated.

## Components

### 1. Endpoint serving code

New package `src/summarizer/serving/`:

- `inference.py` — SageMaker DLC contract: `model_fn(model_dir)` loads
  `AutoModelForSeq2SeqLM`/`AutoTokenizer` onto CUDA when available (g4dn has a
  T4), else CPU; `input_fn(body, content_type)` parses `application/json`
  `{"text": str}` (max 100,000 chars, mirroring `SummarizeRequest`);
  `predict_fn` reuses the chunking logic from
  `src/summarizer/inference/predictor.py` (chunk size = 512 input tokens minus
  prompt/special tokens, max 256 chunks, 128 new tokens, 4 beams);
  `output_fn` returns the `SummarizeResponse` JSON shape (`summary`,
  `input_tokens`, `chunk_count`, `generation_seconds`).
- Import the chunking from the existing `Summarizer` class rather than copying
  it: either instantiate `Summarizer(model_path)` inside `model_fn` (it already
  does device selection and chunked `summarize`) or factor the pure function
  out. Prefer reusing `Summarizer` directly — it returns exactly the response
  dict we need.
- Model dir fallback: if `/opt/ml/model` does not contain config files, search
  one level down before failing (defends against nested tar layouts without
  needing to repack 920 MB).

### 2. Deployment/operations CLI

New module `src/summarizer/serving/deploy.py` exposed as
`uv run summarizer-endpoint <command>`:

- `start` — idempotent: create IAM role if missing, create SageMaker Model
  (DLC image + model.tar.gz S3 URI + execution role), EndpointConfig
  (ml.g4dn.xlarge, 1 instance), Endpoint; wait for `InService`; print invoke
  hint. Re-running when the endpoint exists is a no-op with a message.
- `stop` — delete the Endpoint only (Model + EndpointConfig retained for fast
  restart). This is the billing off-switch.
- `invoke --text-file PATH | --text TEXT` — boto3 `invoke_endpoint`, prints the
  JSON response (used for CLI testing and as the UI's call pattern reference).
- `status` — show endpoint state, instance type, model S3 URI, and whether the
  App Runner service is running.
- `destroy-all` — delete, in order and idempotently: App Runner service →
  Endpoint → EndpointConfig → SageMaker Model(s) → IAM role → ECR repository.
  S3 model artifacts are left untouched (they are training outputs; deletion is
  a separate, explicit user decision).

IAM role `uds-summarizer-sagemaker-execution`:
- Trust: `sagemaker.amazonaws.com`.
- Policy: `s3:GetObject` on the specific model tar prefix, CloudWatch Logs
  create/describe (`logs:CreateLogGroup/Stream`, `logs:PutLogEvents`,
  `logs:DescribeLogStreams`) scoped where feasible.

### 3. Streamlit UI

- `src/summarizer/ui/streamlit_app.py`: textarea for the article (with the
  100,000-char limit noted), "Summarize" button, spinner while invoking,
  rendered summary + metadata (`chunk_count`, `generation_seconds`).
- Calls `invoke_endpoint` via boto3; the endpoint name comes from an env var
  (`SAGEMAKER_ENDPOINT_NAME`, baked at App Runner deploy time).
- Error mapping: endpoint not found / not in service → friendly panel "The
  endpoint is stopped — run `uv run summarizer-endpoint start` (takes ~6–8
  min)"; validation errors → inline message; other AWS errors → short message,
  not a stack trace.

### 4. App Runner deployment

- `docker/Dockerfile.ui`: python:3.12-slim + streamlit + boto3 + the
  `summarizer` package (UI module only needs boto3; install the package with a
  ui extra to keep the image small — no torch).
- `scripts/deploy/ui.sh` (or deploy CLI subcommands): create ECR repo
  `uds-summarizer-ui`, build+push image, create/update App Runner service from
  the ECR image with:
  - instance role granting `sagemaker:InvokeEndpoint` on the one endpoint only,
  - env var `SAGEMAKER_ENDPOINT_NAME`,
  - health check on the Streamlit port (8501), start command
    `streamlit run src/summarizer/ui/streamlit_app.py --server.port 8501 --server.address 0.0.0.0`.
- App Runner access: default public `.awsapprunner.com` URL with an
  auto-generated access role; no custom domain for the demo.

## Data flow

1. User pastes an article in the UI → `{"text": …}` JSON.
2. UI calls `invoke_endpoint` (SigV4, IAM instance role) — synchronous.
3. `inference.py` tokenizes without truncation, partitions into ≤256 chunks,
   generates per chunk (GPU, beams=4, ≤128 new tokens), joins summaries.
4. Response JSON rendered in the UI (summary + chunk count + generation time).
5. `stop` after the demo session ends billing.

## Error handling

| Failure | Behaviour |
|---|---|
| Endpoint stopped/deleted | UI + CLI show start instructions, exit non-zero in CLI |
| Input empty / >100k chars / >256 chunks | 400-style JSON error from `input_fn`/predict path, shown inline in UI |
| Model tar nested layout | `model_fn` searches one level down, then raises a clear error |
| Deploy partially exists (role/model/config from earlier run) | `start`/`destroy-all` are idempotent; each step checks before create/delete |
| g4dn capacity unavailable at deploy time | `start` surfaces the AWS error and suggests retrying; no auto-fallback to costlier instances |

## Testing & acceptance

1. `uv run pytest -q` — existing suite stays green.
2. `start` → endpoint reaches `InService`.
3. `invoke --text-file <sample cnn article>` returns a coherent summary;
   record actual latency (target: a typical 2–4 chunk article in <30 s on the T4).
4. Start Streamlit locally (`streamlit run`) pointed at the live endpoint —
   end-to-end without App Runner first.
5. Deploy UI to App Runner → hit the public URL in a browser → summary
  renders (the real user scenario).
6. `stop` → `status` shows endpoint gone; `invoke` shows the friendly stopped
   message.
7. `destroy-all` → confirm every created resource is gone (list via CLI).

Cost is reported from AWS-side reality after step 5, alongside a per-service
monthly breakdown (endpoint while started/stopped, App Runner, ECR, S3,
data transfer, CloudWatch).

## Teardown story (week 1+)

Single command `uv run summarizer-endpoint destroy-all` removes everything this
work creates. S3 training artifacts are intentionally preserved. Expected
residual bill after teardown: ~$0.

## Cost expectations (us-east-1 on-demand, to confirm after deploy)

- Endpoint: $0 stopped; ~$0.736/hr started → demo week realistically $3–8.
- App Runner: ~$3–6/month at demo traffic (idles to baseline).
- ECR (~0.3 GB image): <$0.10/month. S3 (0.92 GB model): ~$0.02/month.
- CloudWatch logs + data transfer: pennies.

## Out of scope

- Custom domain / HTTPS certs for App Runner.
- Endpoint autoscaling (single fixed instance; demo traffic).
- VPC-only networking (public App Runner → public SageMaker invoke).
- SageMaker Serverless Inference (rejected: 60 s cap).
- CI/CD pipelines; deployment is script-driven from this machine.
