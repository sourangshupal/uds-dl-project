# GitHub Actions to AWS: deployment plan

Status: in progress, 2026-12-10. The published `deployment/aws` branch includes CI,
training image publishing, data preparation, bounded SageMaker training, and
evaluation workflows, plus a SageMaker inference adapter and local contract tests.
CloudFormation stack `uds-summarizer-training` created scoped IAM roles, a GitHub
OIDC provider, and an ECR training repository in `us-east-1`. Integration tokens are
stored in AWS Secrets Manager (`uds-summarizer/training-credentials`) and GitHub
Actions secrets. On 2026-12-10, the 1,000/100/100 data preparation workflow, a
1,000-article BF16 GPU training job (`uds-48511912651-1`, commit `d492b34`), and the
held-out evaluation workflow all succeeded. The model is a small-scale smoke-test
artifact with known repetition and factuality issues. No inference endpoint has been
deployed.

## Objective and branches

Keep `main` as the local-development branch and create `deployment/aws` from it
for AWS infrastructure, container adapters, and GitHub Actions workflows. Merge
shared application fixes through reviewed pull requests to prevent divergence.
The existing local `main` was ahead of `origin/main` when this plan was written;
the deployment branch exists locally and must be published before GitHub can run it.
Record immutable Git commit IDs, image digests, dataset versions, and model
artifact identifiers for every run; do not treat a branch name as an artifact version.

## Overall flow

```text
Local work on main
  -> PR to deployment/aws -> tests and container builds
  -> manual data workflow -> ingest and prepare -> versioned S3 data
  -> manual training workflow -> ECR image + S3 data -> SageMaker training
  -> model artifact + checkpoints in S3, logs in CloudWatch, metrics in W&B/Logfire
  -> evaluation workflow -> held-out metrics + curated quality review
  -> human model review -> manual staging deployment -> health/inference tests
  -> optional reviewed production promotion -> monitoring and rollback
```

Normal pull requests and pushes do not start training or deploy paid endpoints.
The exact workflow triggers and protection rules should be implemented and tested
before use. Staging and production are separate environments, with separate
permissions, secrets, resource names, and artifact records.

GitHub only enables `workflow_dispatch` when the workflow also exists on the
default branch. Since AWS workflows live only on `deployment/aws`, this branch
also supports explicit push markers: `[aws:publish]`, `[aws:data]`, `[aws:train]`,
and `[aws:evaluate]` in a deployment branch commit message. Ordinary pushes do not
run those jobs. Configure the required repository variables before a marked push.
`[aws:train]` creates a billable training job, so use it only for an approved run.
For push-triggered training, set `TRAINING_DATA_S3`, `TRAINING_IMAGE_DIGEST`, and
optionally `TRAINING_RUNTIME_SECONDS`; evaluation uses `EVALUATE_JOB_NAME`.
The current training workflow enforces one on-demand `ml.g5.xlarge`, a four-hour
maximum runtime, an image digest with recorded Git provenance, and a project S3
prefix. Runtime caps limit compute time, not total account spending.

## GitHub Actions workflows

1. **CI (`ci.yml`):** run on pull requests and pushes to the appropriate branches.
   Install locked dependencies, run unit/integration tests, check the DVC graph,
   and build both Docker images using small fixtures. Never download the full
   dataset or model for ordinary CI. Do not expose secrets or AWS permissions to
   untrusted fork pull requests.
2. **Publish (`publish-images.yml`):** after checks pass on the deployment branch,
   build Linux images for the selected AWS architecture, push to ECR, and record
   immutable digests. Publishing an image does not trigger training or deployment.
3. **Data (`data.yml`, manual):** ingest the pinned CNN/DailyMail revision using
   `HF_TOKEN` if needed, validate and select seeded splits, and upload the prepared
   DatasetDict including root metadata to a unique, versioned S3 prefix. Record the
   code commit, dataset revision, seed, configuration, split counts and S3 version.
   The full raw download can be large; verify runner disk/time or use a suitable
   managed job rather than assuming a hosted runner can always handle it.
4. **Train (`train.yml`, manual):** select the exact image digest, prepared S3
   dataset, configuration, execution role and unique checkpoint/output prefixes.
   Review estimated cost, GPU quota, region and capped runtime; submit the existing
   SageMaker training job, poll status, and record the final model S3 URI. A small
   on-demand smoke run precedes a full run; Spot is optional after checkpoint recovery
   is tested. CloudWatch is the AWS job-log source.
5. **Evaluate (`evaluate.yml`, manual or explicitly chained):** retrieve the exact
   model artifact and evaluate it against a versioned, held-out test set and a
   baseline using the same generation settings. Run curated quality checks; publish
   ROUGE, latency, repetition flags and review records to access-controlled storage.
   Review names, numbers, unsupported claims and omissions. The current three
   synthetic cases and ROUGE alone do not establish production readiness. Do not
   automatically promote a model merely because a workflow succeeds.
6. **Deploy staging (`deploy.yml`, manual):** select a reviewed model artifact and
   inference image digest. Deploy to the chosen AWS hosting mode, wait for readiness,
   test health and real inference, inspect CloudWatch/Logfire, and record the release.
   On failure, restore the previous reviewed model/image and check service health.
7. **Production (optional):** promote the same reviewed model and image through a
   protected GitHub environment with a deliberate approval, smoke checks, monitoring,
   and a documented rollback. Do not retrain or silently substitute artifacts during
   promotion. Define cleanup and retention for test endpoints, images and artifacts.

Each workflow needs its own narrow IAM role. GitHub authenticates to AWS with OIDC
and short-lived role credentials; constrain trust to the repository and allowed
branch/environment, and grant `id-token: write` only to jobs that need it. Use
protected GitHub environments for privileged workflows and restrict deployment
branches. Pin and review third-party Actions; grant `GITHUB_TOKEN` minimal permissions.

## Data, evaluation and model lineage

- The existing dataset is `abisee/cnn_dailymail`, config `3.0.0`, revision `96df5e6`.
  The default prepared subset is 1,000 training and 100 validation/test records,
  selected with seed 42. Larger runs require a deliberate config change.
- The FLAN-T5-base revision is pinned in `configs/train.yaml`. The existing local
  1,000-example model and its evaluation are ignored local artifacts; they are not
  automatically in AWS, DVC remote storage, or GitHub.
- Version prepared inputs and evaluation outputs in S3. Preserve a held-out test set;
  use training/validation for training and model selection, and the test set for the
  final comparison. Restrict access to reports containing predictions or source text.
- DVC's configured DAG can version pipeline outputs once an S3 remote, credentials,
  the appropriate S3 integration dependency, and a real recorded run are configured.
  `dvc repro` can trigger expensive training. No DVC remote or valid `dvc.lock` run
  record exists yet; don't falsely attribute the existing local model to a DVC run.
- Track model version, exact input limits, generation settings, number of chunks,
  latency, compute type, and report URI. Current training truncates inputs while
  inference chunks them; review the resulting quality and latency implications.

## Inference hosting

Hosting is a decision to make after quality, memory, cold-start, throughput, latency,
and cost benchmarks. Initial candidate: SageMaker Serverless Inference for sporadic
CPU traffic, if the model and image meet its limits. For long-running jobs consider
SageMaker asynchronous inference; for sustained traffic or GPU requirements compare
real-time hosting. ECS/Fargate is an alternative for a conventional CPU FastAPI service.

The current API exposes port 8000, `/health`, and `/summarize`; it is not a SageMaker
inference container. A separate SageMaker adapter and entrypoint now provide port
8080, `/ping`, `/invocations`, `/opt/ml/model`, and the required `serve` command.
Unit tests, a synthetic-model HTTP test, and a locally built ARM64 Docker image
passed the container smoke test. The local image was approximately 6.3 GB; build
and benchmark the selected AWS architecture and reduce CPU-image dependencies
before choosing a hosting tier. The training image has not been container-tested.
Meaningful health checks must reflect model readiness. Synchronous invocations have
a 60-second processing limit; test long chunked inputs or route them asynchronously.
If exposing a public API, design authentication, rate limiting, request size limits,
and an integration layer; direct SageMaker runtime calls use AWS authentication.

Local container contract check, once Docker is running:

```sh
uv sync --locked --extra dev
docker build -f docker/Dockerfile.sagemaker-inference -t uds-sagemaker-inference:test .
uv run --locked --extra dev sh scripts/test_sagemaker_container.sh uds-sagemaker-inference:test
```

The test creates a small, random synthetic model in a temporary directory; it tests
the HTTP and startup contract, not model quality. CI also builds the local inference
and training images and runs the same container contract test. GitHub Actions has not
yet run on the unpublished branch. The SageMaker service is not a public API.

## Credentials and third-party integrations

The user will configure secrets in GitHub. Required secret names for GitHub jobs are
`HF_TOKEN`, `WANDB_API_KEY`, and `LOGFIRE_TOKEN` when those integrations are enabled;
`WANDB_PROJECT` and optional `WANDB_ENTITY` are non-secret configuration. Hugging Face,
W&B and Logfire have separate credentials. AWS access from Actions should use OIDC,
not long-lived AWS access keys stored in GitHub. Do not print secrets or store them in
source, build arguments, images, model artifacts, logs, or PR output.

GitHub Actions secrets are available to the authorized runner job; they are **not**
automatically available to a SageMaker container after the job is submitted. For
long-running AWS workloads, provision the corresponding secrets separately in AWS
Secrets Manager and give the SageMaker execution role access only to the required
secrets. This could be a carefully scoped, manually triggered provisioning workflow
using GitHub environment secrets, or a user-managed AWS setup. The training entrypoint
now retrieves approved token fields before launching the application. A secret ARN is
passed as non-secret configuration; live retrieval still requires an authorized
Secrets Manager secret and a GPU test. Do not put token values in the SageMaker job
`Environment` or hyperparameters: AWS warns those fields are not for sensitive data.
Network policies must allow approved egress to Hugging Face, W&B and Logfire or use
an alternative staged/offline approach; a job can work without those integrations.

- **W&B:** training metrics, run config and evaluation metrics. Store lineage metadata;
  review SDK metadata/artifact settings and avoid sending raw articles or predictions.
- **Logfire:** application traces and structured numeric events; use CloudWatch for
  AWS-native logs and alarms. Current code suppresses FastAPI arguments/headers, but
  review URL, exception and third-party logging behavior before sensitive traffic.
- **DVC:** use an S3-backed remote and IAM role; do not put AWS keys in `.env` or DVC
  project configuration. Do not upload data or models until access, retention, and
  the intended remote are established.

## Cost and operational controls

Estimate GPU job time, S3, ECR, CloudWatch, network transfer, Secrets Manager and
hosting costs in the chosen AWS Region. Set training runtime caps, budget alerts,
log retention, and endpoint cleanup procedures. Budget notifications are not a hard
spending limit. Record ownership of resources and deletion procedures. Test failures,
timeouts, offline telemetry and rollback; avoid duplicating model artifacts without
clear retention policies.

## Prerequisites and unresolved choices

- AWS account and Region; existing S3 bucket, ECR repositories, IAM roles, OIDC
  provider, quotas, encryption/network policies, and preferred IaC tool.
- First-run budget, maximum runtime, instance capacity, and approved data egress.
- Expected inference traffic, latency, public/private access and authentication.
- GitHub repository access, protected environment names and who can approve releases.
- W&B and Logfire projects, credentials stored securely in GitHub and separately in
  AWS where the container must use them, and any third-party retention requirements.
- Model-quality thresholds, representative evaluation set, and review ownership.

References: [GitHub OIDC for AWS](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws),
[SageMaker training job secret warning](https://docs.aws.amazon.com/cli/latest/reference/sagemaker/create-training-job.html),
[SageMaker custom inference](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html),
[SageMaker Serverless](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html),
[SageMaker asynchronous inference](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html),
and [DVC S3 remotes](https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3).
