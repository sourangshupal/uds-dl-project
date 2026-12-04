# SageMaker GPU training

SageMaker Serverless Inference does not support GPU inference. For training, SageMaker managed training jobs provision GPU instances for the duration of the job. This project does not deploy an AWS inference endpoint.

Before launching, select a Region and budget; verify GPU training quota, capacity and current SageMaker pricing. Configure an AWS profile and a SageMaker execution role with access to your ECR image, S3 data/output/checkpoints and CloudWatch logs. Your submitting identity needs permissions to create/describe jobs and pass the execution role. Never put credentials in this repository.

1. Run ingestion and preparation locally. The image includes `configs/train.yaml`; set its training values before building. SageMaker overrides only data, model output and checkpoint paths.
2. Build `docker/Dockerfile.train` for the target GPU instance architecture, push it to ECR, and sync the **contents** of `data/prepared/cnn_dailymail/` to a dedicated S3 prefix. DatasetDict files and split subdirectories must be at the prefix root. Example: `aws s3 sync data/prepared/cnn_dailymail/ s3://YOUR-BUCKET/prepared/run-1/`.
3. Set `configs/sagemaker.yaml`, then review this dry run; replace all placeholders:

```sh
uv run summarizer-sagemaker --image-uri ACCOUNT.dkr.ecr.REGION.amazonaws.com/uds-train:TAG \
  --role-arn arn:aws:iam::ACCOUNT:role/ROLE \
  --data-s3 s3://YOUR-BUCKET/prepared/run-1/ \
  --output-s3 s3://YOUR-BUCKET/output/ \
  --checkpoint-s3 s3://YOUR-BUCKET/checkpoints/run-1/
```

4. Add `--submit` to create the job after reviewing the settings and estimated cost. Monitor it in SageMaker and CloudWatch. The job has a runtime cap. The example defaults to on-demand; set `spot: true` to use managed Spot with checkpoint recovery. Give every independent run a unique checkpoint prefix to prevent accidental resume from another experiment.
5. Download the resulting `model.tar.gz` from the S3 model artifact URI reported by the completed job, extract it into `artifacts/models/latest`, then run local inference or Docker tests.

A job may fail if quota, capacity, role permissions, internet access for the base model, image architecture, or S3 layout are incorrect. Budget alarms and deletion of temporary S3/ECR artifacts are managed in your AWS account. No resources are provisioned by this repository until explicitly submitted.
