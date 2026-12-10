"""Build a bounded SageMaker request from trusted workflow settings, without secrets."""
import json
import os
import re
import sys


def main():
    e = os.environ
    runtime = int(e["MAX_RUNTIME_SECONDS"])
    if not 60 <= runtime <= 14400:
        raise ValueError("MAX_RUNTIME_SECONDS must be between 60 and 14400")
    digest = e["IMAGE_DIGEST"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("IMAGE_DIGEST must be a sha256 digest")
    image_commit = e["IMAGE_SOURCE_SHA"]
    if not re.fullmatch(r"[0-9a-f]{40}", image_commit):
        raise ValueError("IMAGE_SOURCE_SHA must be a full Git commit")
    bucket = e["DATA_BUCKET"]
    if not re.fullmatch(r"arn:aws:secretsmanager:us-east-1:[0-9]{12}:secret:uds-summarizer/training-[A-Za-z0-9-]+", e["TRAINING_SECRET_ARN"]):
        raise ValueError("TRAINING_SECRET_ARN must identify the project training secret in us-east-1")
    if not e["DATA_S3"].startswith(f"s3://{bucket}/uds-summarizer/datasets/"):
        raise ValueError("DATA_S3 must be under the configured dataset prefix")
    job_name = f"uds-{e['GITHUB_RUN_ID']}-{e['GITHUB_RUN_ATTEMPT']}"
    prefix = f"s3://{bucket}/uds-summarizer/jobs/{job_name}"
    job = {
        "TrainingJobName": job_name,
        "RoleArn": e["SAGEMAKER_ROLE_ARN"],
        "AlgorithmSpecification": {"TrainingImage": f"{e['TRAINING_REPOSITORY_URI']}@{digest}", "TrainingInputMode": "File"},
        "InputDataConfig": [{"ChannelName": "training", "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": e["DATA_S3"], "S3DataDistributionType": "FullyReplicated"}}}],
        "OutputDataConfig": {"S3OutputPath": f"{prefix}/output/"},
        "CheckpointConfig": {"S3Uri": f"{prefix}/checkpoints/", "LocalPath": "/opt/ml/checkpoints"},
        "ResourceConfig": {"InstanceType": "ml.g5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 30},
        "StoppingCondition": {"MaxRuntimeInSeconds": runtime},
        "EnableManagedSpotTraining": False,
        "Environment": {"UDS_SECRET_ARN": e["TRAINING_SECRET_ARN"], "UDS_REQUIRE_CUDA": "1", "AWS_DEFAULT_REGION": "us-east-1", "WANDB_PROJECT": "uds-summarizer", "WANDB_LOG_MODEL": "false"},
        "Tags": [{"Key": "Project", "Value": "uds-summarizer"}, {"Key": "ImageGitCommit", "Value": image_commit}, {"Key": "WorkflowGitCommit", "Value": e["GITHUB_SHA"]}],
    }
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)
    print(f"Prepared {job_name}; maximum GPU runtime {runtime} seconds")


if __name__ == "__main__":
    main()
