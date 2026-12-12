# SageMaker GPU Training

The complete from-scratch AWS setup guide — IAM user, AWS CLI, CloudFormation OIDC roles, ECR, Secrets Manager, GitHub Actions workflows, direct CLI submission, cost sizing, and cleanup — is in **[AWS.md](AWS.md)**.

### Job Lifecycle

```mermaid
sequenceDiagram
    participant User as Local CLI
    participant SM as SageMaker API
    participant VM as Training Container (ml.g5.xlarge)
    participant S3 as Amazon S3

    User->>SM: summarizer-sagemaker (dry run prints JSON)
    User->>SM: --submit (create_training_job)
    SM->>VM: Provision instance & start entrypoint ("train")
    VM->>VM: secret_bootstrap.py loads tokens from Secrets Manager
    VM->>S3: Load prepared DatasetDict (/opt/ml/input/data/training)
    VM->>VM: Fine-tune FLAN-T5 (BF16, random windows) + checkpoints
    VM->>S3: Save model.tar.gz (/opt/ml/model) & checkpoints
    SM-->>User: TrainingJobStatus = Completed (or Stopped at runtime cap)
```

## Quick Reference

1. **Build & publish the training image** (`docker/Dockerfile.train`) to ECR for `linux/amd64`.
2. **Prepare and upload data:** sync the contents of `data/prepared/cnn_dailymail/` to an S3 prefix so split directories and `dataset_dict.json` sit at the prefix root.
3. **Configure `configs/sagemaker.yaml`:** single `ml.g5.xlarge`, runtime cap (`max_runtime_seconds`), 30 GB volume, `spot: false` by default.
4. **Dry-run submission** (prints the job JSON without creating anything):

   ```sh
   uv run --locked summarizer-sagemaker \
     --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-training@sha256:<digest> \
     --role-arn <TrainingRoleArn> \
     --data-s3 s3://<bucket>/uds-summarizer/datasets/run-1/ \
     --output-s3 s3://<bucket>/uds-summarizer/manual/output/ \
     --checkpoint-s3 s3://<bucket>/uds-summarizer/manual/checkpoints/ \
     --secret-arn <SecretsManagerArn>
   ```

5. Append `--submit` to launch the job. SageMaker maps `/opt/ml/input/data/training`, `/opt/ml/model`, and `/opt/ml/checkpoints` automatically; `secret_bootstrap.py` retrieves integration tokens from Secrets Manager.
6. Extract the resulting `model.tar.gz` with `uv run --locked python scripts/extract_model.py /tmp/model.tar.gz artifacts/models/cloud` and evaluate it before deployment.
