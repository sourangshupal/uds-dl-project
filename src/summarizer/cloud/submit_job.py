import argparse
import json
import time
import boto3
from summarizer.config import load_config
from summarizer.observability import observed
import logfire


@observed("SageMaker job submission")
def main():
    p = argparse.ArgumentParser(description="Prepare or submit a capped SageMaker training job")
    p.add_argument("--config", default="configs/sagemaker.yaml")
    p.add_argument("--image-uri", required=True, help="ECR URI for the training image")
    p.add_argument("--role-arn", required=True)
    p.add_argument("--data-s3", required=True, help="S3 prefix containing the prepared DatasetDict")
    p.add_argument("--output-s3", required=True)
    p.add_argument("--checkpoint-s3", required=True)
    p.add_argument("--secret-arn", help="Secrets Manager ARN containing integration credentials")
    p.add_argument("--wandb-project", default="uds-summarizer")
    p.add_argument("--job-name", default=None)
    p.add_argument("--submit", action="store_true", help="Actually create the training job; default is dry run")
    args = p.parse_args()
    cfg = load_config(args.config)
    if cfg["spot"] and cfg["max_wait_seconds"] <= cfg["max_runtime_seconds"]:
        p.error("For Spot, max_wait_seconds must exceed max_runtime_seconds")
    if any(not uri.startswith("s3://") for uri in (args.data_s3, args.output_s3, args.checkpoint_s3)):
        p.error("Data, output and checkpoint locations must be S3 URIs")
    job = {"TrainingJobName": args.job_name or f"summarizer-{int(time.time())}", "RoleArn": args.role_arn,
           "AlgorithmSpecification": {"TrainingImage": args.image_uri, "TrainingInputMode": "File"},
           "InputDataConfig": [{"ChannelName": "training", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": args.data_s3, "S3DataDistributionType": "FullyReplicated"}}}],
           "OutputDataConfig": {"S3OutputPath": args.output_s3},
           "ResourceConfig": {"InstanceType": cfg["instance_type"], "InstanceCount": cfg["instance_count"], "VolumeSizeInGB": cfg["volume_size_gb"]},
           "StoppingCondition": {"MaxRuntimeInSeconds": cfg["max_runtime_seconds"]},
           "CheckpointConfig": {"S3Uri": args.checkpoint_s3, "LocalPath": "/opt/ml/checkpoints"},
           "EnableManagedSpotTraining": cfg["spot"]}
    if cfg["instance_count"] != 1:
        p.error("This trainer supports one instance only")
    if args.secret_arn:
        if not args.secret_arn.startswith("arn:"):
            p.error("--secret-arn must be an ARN")
        job["Environment"] = {"UDS_SECRET_ARN": args.secret_arn, "WANDB_PROJECT": args.wandb_project, "WANDB_LOG_MODEL": "false"}
    if cfg["spot"]:
        job["StoppingCondition"]["MaxWaitTimeInSeconds"] = cfg["max_wait_seconds"]
    print(json.dumps(job, indent=2))
    if args.submit:
        client = boto3.client("sagemaker", region_name=cfg["region"])
        print(json.dumps(client.create_training_job(**job), default=str, indent=2))
        logfire.info("SageMaker job submitted", instance_type=cfg["instance_type"], spot=cfg["spot"])
    else:
        logfire.info("SageMaker job dry run", instance_type=cfg["instance_type"], spot=cfg["spot"])
        print("Dry run only; pass --submit to create the job.")

if __name__ == "__main__":
    main()
