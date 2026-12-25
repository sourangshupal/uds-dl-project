# SageMaker GPU training and inference endpoints

SageMaker Serverless Inference does not support GPU inference. For training, SageMaker managed training jobs provision GPU instances for the duration of the job. This project also deploys the trained model as an on-demand real-time inference endpoint via `summarizer-endpoint`.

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

## Real-time inference endpoint (on-demand)

The serving stack serves a combined artifact (`model-with-code.tar.gz`): the trained
model tar with `code/inference.py` + `code/predictor.py` injected, which the Hugging
Face PyTorch inference DLC loads via `SAGEMAKER_PROGRAM`. Rebuild it from a training
output with:

```sh
scripts/package_serving_artifact.sh   s3://sagemaker-us-east-1-685057748560/uds-summarizer/jobs/<run>/output/<run>/output/model.tar.gz   s3://sagemaker-us-east-1-685057748560/uds-summarizer/serving/model-with-code.tar.gz
```

Serving code (`src/summarizer/serving/inference.py`) reuses the local chunking
`Summarizer`; keep the injected copies in sync by repackaging after editing them.

```sh
uv run summarizer-endpoint start    # create IAM role + model + config + endpoint (~6-8 min)
uv run summarizer-endpoint status
uv run summarizer-endpoint invoke --text-file article.txt
uv run summarizer-endpoint stop     # delete the endpoint; billing stops here
uv run summarizer-endpoint destroy-all   # delete every resource this stack created
```

- Instance: `ml.g4dn.xlarge` on-demand in us-east-1 (~$0.736/hr while the endpoint
  exists, $0 after `stop`). If `start` fails with `ResourceLimitExceeded`, request a
  quota increase for `ml.g4dn.xlarge` endpoint usage in Service Quotas.
- The endpoint has no public URL; invokes are IAM-authenticated via boto3
  (`sagemaker:InvokeEndpoint`).
- `destroy-all` removes the UI express service, endpoint, config, model, IAM roles
  and the ECR repository, waiting for each async deletion in turn. S3 artifacts are
  left in place.

## Streamlit UI on ECS Express Mode

A thin Streamlit UI (`src/summarizer/ui/streamlit_app.py`) invokes the endpoint via
boto3 and is deployed as an ECR image behind an ECS Express Mode service (App Runner
is closed to new customers; ECS Express Mode is AWS's recommended replacement and
similarly yields a managed HTTPS URL from a single container image):

```sh
uv run summarizer-endpoint deploy-ui   # prints the docker build/push commands
docker build --platform linux/amd64 -f docker/Dockerfile.ui -t <acct>.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-ui:latest .
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <acct>.dkr.ecr.us-east-1.amazonaws.com
docker push <acct>.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-ui:latest
uv run summarizer-endpoint deploy-ui   # create the Express Mode service from the pushed image
```

> Image-tag caveat: Fargate caches images by tag, so re-pushing `:latest` may keep
> running the old bits. After changing the UI, push a new immutable tag and update
> the service with it:
> `uv run summarizer-endpoint deploy-ui --image-tag v2-amd64`.

`deploy-ui` ensures three IAM roles (task execution role with the managed
`AmazonECSTaskExecutionRolePolicy`, a task role scoped to `sagemaker:InvokeEndpoint` on
this endpoint, and an infrastructure role with
`AmazonECSInfrastructureRoleforExpressGatewayServices`), then creates the service via
the ECS Express Gateway API (256 CPU / 512 MB defaults, port 8501) and prints the
`*.ecs.us-east-1.on.aws` endpoint URL once the service is ACTIVE. Fargate/ALB costs run
~$10-20/month while the service is up; scale the service to 0 tasks between demos to
stop Fargate charges. The UI shows an "endpoint is stopped" message with start
instructions whenever the endpoint is down.
