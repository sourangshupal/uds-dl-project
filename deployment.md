# AWS deployment and CI/CD plan

## Purpose and current status

This document describes the proposed AWS architecture for the text summarization project and its GitHub Actions workflows. It is a plan, not a record of resources already deployed.

The local project ingests and prepares CNN/DailyMail, trains a Transformers sequence-to-sequence model, evaluates summaries, and serves a separate FastAPI inference application. The inference Docker image has been built and tested locally. A small local run fine-tuned FLAN-T5-base on 16 examples to verify the pipeline; it is **not** a quality-validated production model. The API can hallucinate facts. A 10-example baseline is only a smoke test, not evidence of production quality.

The first AWS milestone is a **small, capped SageMaker AI GPU training job**, followed by local evaluation of the resulting model. Cloud inference deployment is a later milestone, after the candidate model and serving configuration are evaluated.

## Architecture

```mermaid
flowchart LR
    subgraph Local[Local development]
        HF[Hugging Face dataset and base model]
        PREP[Ingest and prepare data]
        LOCAL[Local evaluation and API tests]
    end
    subgraph GitHub[GitHub]
        PR[Pull request] --> CI[CI: tests and image builds]
        MAIN[Merge to main] --> PUBLISH[Build and publish images]
        RUN[Manual training workflow]
        RELEASE[Manual deployment workflow]
    end
    subgraph AWS[AWS]
        S3D[(S3: versioned data)]
        ECR[(ECR: training and inference images)]
        TRAIN[SageMaker AI: GPU training job]
        S3M[(S3: checkpoints and model artifacts)]
        EVAL[Evaluate and review candidate]
        SERVE[Later: inference endpoint]
        CW[CloudWatch logs and metrics]
        IAM[IAM roles and permissions]
    end
    HF --> PREP --> S3D
    PUBLISH --> ECR
    RUN --> TRAIN
    S3D --> TRAIN
    ECR --> TRAIN
    TRAIN --> S3M
    TRAIN --> CW
    IAM -. access .-> TRAIN
    S3M --> LOCAL
    S3M --> EVAL
    EVAL --> RELEASE --> SERVE
    ECR --> SERVE
```

GitHub Actions would authenticate to AWS using OpenID Connect (OIDC) and short-lived IAM role credentials. Pull requests from untrusted forks should run without AWS credentials. Training and deployment are intentionally not started automatically by ordinary code pushes.

## AWS services

| Service | Responsibility | Stage |
| --- | --- | --- |
| Amazon S3 | Store prepared dataset splits, base-model artifacts if staged, checkpoints, trained models and evaluation reports. | Training and later hosting |
| Amazon ECR | Store versioned training and inference container images. | Training and later hosting |
| Amazon SageMaker AI Training | Provision an instance for a training job, run the training container and save its model artifact. | First AWS milestone |
| AWS IAM | Grant the submitting identity, GitHub Actions roles and SageMaker execution role the minimum required access. | First AWS milestone |
| Amazon CloudWatch | Store job logs and expose operational metrics; later monitor inference. | First AWS milestone |
| Service Quotas | Check the account's GPU training quota in the selected Region. | Before training |
| AWS Budgets | Send spending alerts; combine with training job runtime limits and cleanup. | Before training |
| SageMaker AI Inference | Candidate model hosting service, selected after quality and latency tests. | Later |
| API Gateway and an integration service | Optional application-facing authenticated API, if users need a conventional public HTTP interface. | Later, if required |

SageMaker managed training is instance-based: a job requests a particular instance and SageMaker manages its lifecycle. **SageMaker Serverless Inference is a different service mode and does not support GPUs.** See [SageMaker Serverless Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html).

## Data and artifact layout

Use a project-specific bucket or approved prefixes in an existing bucket. Names and Region remain to be selected.

```text
s3://<project-bucket>/
├── datasets/cnn-dailymail/<dataset-version>/
│   ├── train/
│   ├── validation/
│   └── test/
├── base-models/flan-t5-base/<model-revision>/    # if staged in S3
├── checkpoints/<training-run>/
├── models/<training-run>/
└── evaluations/<training-run>/
```

The prepared Hugging Face DatasetDict must retain its root metadata files and split directories when uploaded. Avoid uploading `.venv`, credentials or unnecessary local files. Keep the held-out test split separate from training and model selection.

Record the source Git commit, ECR image digest, dataset ID and revision, base-model revision, training configuration, SageMaker job name, model artifact URI and evaluation report for every run. `configs/train.yaml` currently uses the mutable model revision `main`; pin an exact revision before a reproducible cloud run.

## Stage 1: SageMaker GPU training

1. Select the AWS Region, first-run budget, account and resource names. Check SageMaker GPU instance quotas, availability and current Region-specific pricing.
2. Verify or create the required S3 location, ECR repository, IAM execution role and logging permissions. Choose encryption and network settings appropriate for the account.
3. Upload a small, versioned prepared dataset. The existing local default selects 1,000 training, 100 validation and 100 test examples; start the cloud smoke test with a smaller subset.
4. Build the training image for the selected instance's CPU architecture and GPU runtime, test its SageMaker entrypoint and publish it to ECR.
5. Make the pinned base model available to the job. Either allow the container outbound access to Hugging Face or stage the model in S3 and adapt the training input configuration to load it locally. The current code loads the configured Hugging Face model ID; S3-staged base-model loading requires implementation.
6. Submit one on-demand GPU job with a maximum runtime, a single instance and a small dataset. Capture CloudWatch logs and job status. The current job launcher defaults to dry run; `--submit` creates a billable job.
7. Retrieve the model artifact, load it in the independent inference pipeline, and evaluate the same held-out examples as the baseline. Review unsupported claims, missing facts, names and numbers as well as ROUGE and latency.
8. Only after the smoke job succeeds, choose the full run configuration and cost limit. For longer training runs, consider Managed Spot Training with checkpointing, a distinct checkpoint prefix per run, and a maximum wait time. Spot capacity can be interrupted or unavailable. [Managed Spot Training](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html) and [SageMaker checkpoints](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints.html).

`configs/sagemaker.yaml` contains example values, including `us-east-1` and `ml.g5.xlarge`; these are **not selections or verified availability**. The `docs/sagemaker.md` file describes the present launcher and container workflow. Both the SageMaker training image and AWS job remain to be tested end to end.

## Stage 2: inference deployment

First test the candidate artifact locally and compare it with the original FLAN-T5 model. Choose a hosting option only after measuring response time, memory use, quality, expected traffic and cost.

- **Candidate for intermittent traffic: SageMaker Serverless Inference on CPU.** Test model and container size, memory requirements, cold starts and latency. It does not support GPUs.
- **Candidate for steady traffic or lower latency: SageMaker real-time inference.** Choose an appropriate CPU or GPU instance. A running endpoint incurs charges even when idle; remove it when testing is complete.
- **Application access:** if clients need a public HTTP API, design authentication, authorization, rate limits and an integration layer around the inference endpoint. Direct SageMaker invocation uses AWS authentication.

The current local FastAPI application exposes `/health` and `/summarize` on port 8000. A SageMaker inference container needs a compatible startup and HTTP contract, including port 8080, health checks at `/ping`, and inference requests at `/invocations`. Model artifacts are made available under `/opt/ml/model`. Implement and test an adapter before deploying. Synchronous real-time processing has a 60-second request limit; chunking long articles can exceed it, so evaluate input limits or an asynchronous/batch design. See [SageMaker custom inference code](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html).

The inference pipeline currently splits long documents into token chunks and concatenates their independently generated summaries. This covers source tokens but may produce repetitive, lengthy or unsupported text. Training currently truncates inputs to its configured limit; this mismatch must be considered when designing experiments and evaluating quality.

## GitHub Actions CI/CD

These workflows are **proposed and not yet implemented**. Workflow definitions belong in `.github/workflows/`.

| Workflow | Trigger | Action |
| --- | --- | --- |
| `ci.yml` | Pull request and push to `main` | Install locked dependencies with `uv`, run tests and build Docker images. Use small fixtures; do not download the full model or dataset. Do not expose AWS credentials to untrusted PR code. |
| `publish-images.yml` | Successful checks on `main` | Assume an AWS role via OIDC; build and push training and inference images to ECR, tagged by Git commit. Record image digests. No training job is started. |
| `train.yml` | Manual workflow dispatch | Use a selected image digest, dataset revision and bounded training configuration to submit and monitor a SageMaker job. Record job status, logs and artifact URI. |
| Evaluation | Initially a deliberate post-training step | Evaluate the candidate on a fixed held-out sample against a recorded baseline. Publish metrics and sample outputs without automatically promoting a model. |
| `deploy.yml` | Manual workflow dispatch, after evaluation | Deploy a specified, reviewed image and model artifact to the chosen inference environment; run health and smoke checks. Add only once hosting is designed. |

Pin GitHub Actions to trusted immutable versions, grant the GitHub token minimal permissions and restrict concurrent deployments to the same environment. Configure AWS OIDC trust to the intended GitHub repository and branch or protected environment, and scope IAM roles separately for publishing, training and deployment where practical. GitHub jobs that request OIDC tokens need `id-token: write`; credentials are short-lived. See [GitHub's AWS OIDC guide](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws).

GitHub environments can restrict deployment branches and optionally require reviewers when desired. See [GitHub deployment environments](https://docs.github.com/en/actions/concepts/workflows-and-actions/deployment-environments).

## Costs, monitoring and cleanup

- Estimate training, data transfer, S3 storage, ECR storage, logs and any endpoint charges for the selected Region before launching resources. No cost estimate is fixed in this plan.
- Set a maximum SageMaker training runtime and, for Spot jobs, a maximum wait. Configure AWS Budgets and CloudWatch alerts as appropriate. **Budget alerts are not a hard spending cap.**
- Use CloudWatch logs to diagnose startup, data access, model download and GPU issues. Record job completion status and artifact URI.
- Delete test endpoints when finished; review and clean up unnecessary ECR images, checkpoints, S3 objects and log retention according to the agreed retention policy.
- Avoid committing credentials, model weights or raw data. Configure narrowly scoped access to S3 and ECR; use temporary credentials instead of long-lived AWS keys in GitHub.

## Decisions and prerequisites

Before provisioning AWS resources, determine:

1. AWS account and Region; preferred development environment and existing resource names.
2. First smoke-test spending target and acceptable training runtime.
3. SageMaker GPU quota, regional availability and current instance pricing.
4. Existing S3 bucket, ECR repository, SageMaker execution role and GitHub OIDC provider, or how they should be created.
5. Whether the base model should be staged in S3 or accessed over the internet by the job.
6. Expected inference usage, latency, authentication and retention requirements, before choosing a hosting service.

No AWS CLI commands, resource provisioning, endpoint deployment or GitHub Actions configuration are performed by this document.
