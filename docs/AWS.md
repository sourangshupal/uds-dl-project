# AWS Deployment Guide (SageMaker AI + GitHub Actions)

This guide walks through setting up the complete AWS training pipeline from scratch: configuring the AWS CLI and IAM user, deploying the CloudFormation stack, configuring GitHub OIDC and Secrets Manager, running the data/training/evaluation workflows, and cleaning up resources.

## Architecture Overview

- **GitHub Actions → AWS:** Authenticates via **OpenID Connect (OIDC)** and assumes a scoped IAM role (`GitHubRole`) using short-lived credentials. No long-lived AWS access keys are stored in GitHub.
- **Container registry:** **Amazon ECR** (`uds-summarizer-training`) stores immutable, scan-on-push training images tagged with the source Git commit.
- **Managed GPU training:** **Amazon SageMaker AI** runs one `ml.g5.xlarge` (NVIDIA A10G, 24 GB VRAM) instance with a hard runtime cap.
- **Data & artifacts:** Prepared `DatasetDict` splits, checkpoints, `model.tar.gz`, and evaluation reports live in **Amazon S3** under `uds-summarizer/`.
- **Secrets:** `HF_TOKEN`, `WANDB_API_KEY`, and `LOGFIRE_TOKEN` live in **AWS Secrets Manager** (`uds-summarizer/training-credentials`). The training container receives only the secret ARN and loads the tokens in memory at startup via `secret_bootstrap.py`.

### AWS CI/CD & Training Flow

```mermaid
sequenceDiagram
    autonumber
    participant Dev as Developer (AWS CLI / gh)
    participant GH as GitHub Actions
    participant AWS as AWS IAM / CloudFormation
    participant ECR as Amazon ECR
    participant S3 as Amazon S3
    participant SM as Secrets Manager
    participant Sage as SageMaker (ml.g5.xlarge)

    Dev->>AWS: Deploy infra/aws-training.yaml (OIDC, GitHubRole, TrainingRole, ECR)
    Dev->>GH: Set repo variables + encrypted secrets
    Dev->>SM: Create uds-summarizer/training-credentials
    Dev->>GH: 1. Run "Publish training image"
    GH->>AWS: Assume GitHubRole via OIDC (short-lived token)
    GH->>ECR: Push immutable training image (git-<sha> tag)
    Dev->>GH: 2. Run "Prepare training data"
    GH->>S3: Upload prepared DatasetDict (2k / 100 / 100)
    Dev->>GH: 3. Run "Run bounded SageMaker training"
    GH->>Sage: create-training-job (image digest + S3 URI + Secret ARN + 1h cap)
    Sage->>ECR: Pull training image
    Sage->>S3: Download dataset channel
    Sage->>SM: secret_bootstrap.py fetches HF/W&B/Logfire tokens
    Sage->>Sage: Fine-tune on GPU (BF16 + NaN guard) & write checkpoints
    Sage->>S3: Upload model.tar.gz
    Dev->>GH: 4. Run "Evaluate SageMaker model"
    GH->>S3: Download model + test split → run ROUGE & quality → upload reports
```

---

## Step 1: AWS Account, IAM User & CLI Setup

### 1.1 Create a scoped IAM user

1. In the AWS Console (or via an admin CLI), create an IAM user named **`usd-capstone`**.
2. Attach permissions needed to manage the project's CloudFormation stack, S3 prefixes, ECR repository, Secrets Manager secrets, SageMaker training jobs, and CloudWatch logs (administrator access on a personal/sandbox account, or a scoped policy in a shared account).
3. Create an **access key** for CLI use.

### 1.2 Install and configure the AWS CLI

```sh
# macOS
brew install awscli

# Configure the default profile and region (us-east-1 is required by the workflows)
aws configure
# AWS Access Key ID: <your-access-key-id>
# AWS Secret Access Key: <your-secret-access-key>
# Default region name: us-east-1
# Default output format: json
```

Verify your identity and region:

```sh
aws sts get-caller-identity
aws configure get region   # must print us-east-1
```

### 1.3 Check GPU quota and pricing

```sh
# Verify one ml.g5.xlarge training instance is available in Service Quotas (console or CLI)
# Verify current on-demand price in us-east-1 ($1.408/hour at time of verification)
aws pricing get-products --region us-east-1 --service-code AmazonSageMaker \
  --filters Type=TERM_MATCH,Field=instanceType,Value=ml.g5.xlarge \
  --max-results 5 --output json | head -n 40
```

---

## Step 2: Deploy the CloudFormation Stack

The template `infra/aws-training.yaml` creates:
- A GitHub OIDC identity provider (`token.actions.githubusercontent.com`).
- An immutable ECR repository `uds-summarizer-training`.
- A SageMaker execution role (`TrainingRole`) with least-privilege S3, ECR, CloudWatch Logs, and Secrets Manager access.
- A GitHub Actions role (`GitHubRole`) trusted only for the exact repository + `deployment/aws` branch (using GitHub's immutable owner/repo IDs).

1. Find or create an S3 bucket in `us-east-1` (for example, the default SageMaker bucket `sagemaker-us-east-1-<account-id>`).
2. Deploy the stack:

```sh
export AWS_REGION=us-east-1
export DATA_BUCKET=sagemaker-us-east-1-$(aws sts get-caller-identity --query Account --output text)

aws cloudformation deploy \
  --template-file infra/aws-training.yaml \
  --stack-name uds-summarizer-training \
  --parameter-overrides \
      DataBucket="$DATA_BUCKET" \
      DataPrefix=uds-summarizer \
      GitHubRepository="sourangshupal@17902554/uds-dl-project@1483503993" \
      GitHubBranch="deployment/aws" \
  --capabilities CAPABILITY_IAM
```

3. Read the stack outputs:

```sh
aws cloudformation describe-stacks --stack-name uds-summarizer-training \
  --query 'Stacks[0].Outputs' --output table
```

Note the three outputs: `GitHubRoleArn`, `TrainingRoleArn`, and `TrainingRepositoryUri`.

---

## Step 3: Configure GitHub Variables & Secrets

Install the [GitHub CLI (`gh`)](https://cli.github.com/) and authenticate with `gh auth login`. Then set the repository variables (non-secret configuration):

```sh
REPO="sourangshupal/uds-dl-project"
ROLE_PREFIX="arn:aws:iam::$(aws sts get-caller-identity --query Account --output text)"

gh variable set AWS_ROLE_ARN          --repo "$REPO" --body "$(aws cloudformation describe-stacks --stack-name uds-summarizer-training --query "Stacks[0].Outputs[?OutputKey=='GitHubRoleArn'].OutputValue" --output text)"
gh variable set SAGEMAKER_ROLE_ARN    --repo "$REPO" --body "$(aws cloudformation describe-stacks --stack-name uds-summarizer-training --query "Stacks[0].Outputs[?OutputKey=='TrainingRoleArn'].OutputValue" --output text)"
gh variable set TRAINING_REPOSITORY_URI --repo "$REPO" --body "$(aws cloudformation describe-stacks --stack-name uds-summarizer-training --query "Stacks[0].Outputs[?OutputKey=='TrainingRepositoryUri'].OutputValue" --output text)"
gh variable set DATA_BUCKET           --repo "$REPO" --body "$DATA_BUCKET"
```

Add the encrypted Actions secrets (used by the data-prep and evaluation workflows):

```sh
gh secret set HF_TOKEN        --repo "$REPO"
gh secret set WANDB_API_KEY   --repo "$REPO"
gh secret set LOGFIRE_TOKEN   --repo "$REPO"
```

---

## Step 4: Create the Training Secret in AWS Secrets Manager

The SageMaker container retrieves its tokens at startup from Secrets Manager. The secret name **must** start with `uds-summarizer/training-` to match the IAM policy (`TrainingRole` allows `secretsmanager:GetSecretValue` only on that prefix).

```sh
aws secretsmanager create-secret \
  --region us-east-1 \
  --name uds-summarizer/training-credentials \
  --description "Integration tokens for uds-summarizer SageMaker training" \
  --secret-string '{"HF_TOKEN":"your-hf-token","WANDB_API_KEY":"your-wandb-key","LOGFIRE_TOKEN":"your-logfire-token"}' \
  --tags Key=Project,Value=uds-summarizer
```

Register the resulting ARN (including AWS's random `-XXXXXX` suffix) as a GitHub variable:

```sh
SECRET_ARN=$(aws secretsmanager describe-secret --region us-east-1 --secret-id uds-summarizer/training-credentials --query ARN --output text)
gh variable set TRAINING_SECRET_ARN --repo "$REPO" --body "$SECRET_ARN"
```

---

## Step 5: Run the Pipeline

### Option A: Via GitHub Actions

Because the AWS workflows live on `deployment/aws` (not the default branch), you can trigger them either manually with `gh workflow run` or with explicit commit-message markers.

#### 1. Build & publish the training image

```sh
gh workflow run "Publish training image" --repo "$REPO" --ref deployment/aws
# Or push a commit on deployment/aws containing [aws:publish] in its message.
```

When it finishes, copy the printed `sha256:...` digest and save it:

```sh
gh variable set TRAINING_IMAGE_DIGEST --repo "$REPO" --body "sha256:<your-digest>"
```

#### 2. Prepare and upload the dataset

```sh
gh workflow run "Prepare training data" --repo "$REPO" --ref deployment/aws
```

This runs `summarizer-ingest` and `summarizer-prepare` on the runner and uploads the splits to `s3://$DATA_BUCKET/uds-summarizer/datasets/run-<run_id>-<attempt>/`. Copy that S3 URI from the job log.

#### 3. Launch bounded GPU training

```sh
gh workflow run "Run bounded SageMaker training" --repo "$REPO" --ref deployment/aws \
  -f data_s3="s3://$DATA_BUCKET/uds-summarizer/datasets/run-<run_id>-1/" \
  -f image_digest="sha256:<your-digest>" \
  -f max_runtime_seconds="3600"
```

`scripts/create_training_request.py` enforces:
- Single on-demand `ml.g5.xlarge`, 30 GB volume, `MaxRuntimeInSeconds` between 60 and 14,400 (4 hours).
- Image digest verification + Git commit provenance tag.
- `UDS_REQUIRE_CUDA=1`, `AWS_DEFAULT_REGION=us-east-1`, `WANDB_LOG_MODEL=false`.

#### 4. Evaluate the trained model

```sh
gh workflow run "Evaluate SageMaker model" --repo "$REPO" --ref deployment/aws \
  -f job_name="uds-<run_id>-1"
```

This downloads `model.tar.gz` and the prepared dataset, runs ROUGE + the 4-case quality review on a CPU runner (~25 min), and uploads reports to `s3://$DATA_BUCKET/uds-summarizer/jobs/<job-name>/evaluation/`.

### Option B: Direct CLI Submission (No CI/CD)

After syncing a prepared dataset to S3, you can submit a job directly from your terminal using the built-in dry-run-first launcher:

```sh
uv run --locked summarizer-sagemaker \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-training@sha256:<digest> \
  --role-arn <TrainingRoleArn> \
  --data-s3 s3://$DATA_BUCKET/uds-summarizer/datasets/run-1/ \
  --output-s3 s3://$DATA_BUCKET/uds-summarizer/manual/output/ \
  --checkpoint-s3 s3://$DATA_BUCKET/uds-summarizer/manual/checkpoints/ \
  --secret-arn "$SECRET_ARN"

# Review the printed JSON, then append --submit to create the billable job.
```

Monitor and retrieve artifacts:

```sh
aws sagemaker describe-training-job --training-job-name <job-name> --region us-east-1
aws logs tail /aws/sagemaker/TrainingJobs --follow --region us-east-1
aws s3 cp s3://$DATA_BUCKET/uds-summarizer/manual/output/<job-name>/output/model.tar.gz /tmp/model.tar.gz
uv run --locked python scripts/extract_model.py /tmp/model.tar.gz artifacts/models/cloud
```

---

## Step 6: GPU Sizing & Cost Controls

Measured on `ml.g5.xlarge` (A10G, BF16, `batch_size=4`, `grad_accum=2`):

| Training samples | Pure training time | Total job time (est.) | On-demand cost ($1.408/hr) |
|---|---:|---:|---:|
| **1,000** (batch 1 baseline) | 158s | ~6 min | $0.14 |
| **2,000** (batch 4 benchmark) | 121s | ~5.5 min | $0.12 |
| **50,000** | ~51 min | ~1 hour | ~$1.40 |
| **100,000** | ~1h 41m | ~1.8 hours | ~$2.55 |

- **Use BF16:** FLAN-T5 overflows in FP16 on CUDA (`loss: 0.0`, `grad_norm: nan`). The trainer auto-selects BF16 on Ampere+ GPUs.
- **Runtime caps are not budget caps:** They limit instance compute time only. Set an AWS Budget alert for account-level visibility.
- **Optional Spot training:** Set `spot: true` in `configs/sagemaker.yaml` for ~50–70% savings; checkpoints every 100 steps allow automatic resume after interruption.

## Step 7: Cleanup

To avoid ongoing storage charges after testing:

```sh
# List and delete stale ECR images (keep the digest referenced by TRAINING_IMAGE_DIGEST)
aws ecr list-images --repository-name uds-summarizer-training --region us-east-1

# Delete test job artifacts / checkpoints from S3
aws s3 rm s3://$DATA_BUCKET/uds-summarizer/jobs/<old-job-name>/ --recursive

# Delete the Secrets Manager secret (schedules deletion)
aws secretsmanager delete-secret --region us-east-1 --secret-id uds-summarizer/training-credentials --recovery-window-in-days 7

# Tear down the entire CloudFormation stack (ECR repo must be empty first)
aws cloudformation delete-stack --stack-name uds-summarizer-training
```

For common errors (NaN loss, `NoRegionError`, ARN validation, etc.), see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
