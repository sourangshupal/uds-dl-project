import json
import os
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/create_training_request.py"


def settings():
    return {**os.environ, "MAX_RUNTIME_SECONDS": "7200", "IMAGE_DIGEST": "sha256:" + "a" * 64, "IMAGE_SOURCE_SHA": "b" * 40,
            "DATA_BUCKET": "example-bucket", "DATA_S3": "s3://example-bucket/uds-summarizer/datasets/run-1/",
            "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": "a" * 40,
            "SAGEMAKER_ROLE_ARN": "arn:aws:iam::123456789012:role/training",
            "TRAINING_REPOSITORY_URI": "123456789012.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-training",
            "TRAINING_SECRET_ARN": "arn:aws:secretsmanager:us-east-1:123456789012:secret:uds-summarizer/training-credentials-Ab12Cd"}


def test_request_limits_and_secret_reference(tmp_path):
    target = tmp_path / "request.json"
    subprocess.run([sys.executable, str(SCRIPT), str(target)], env=settings(), check=True, capture_output=True)
    job = json.loads(target.read_text())
    assert job["ResourceConfig"]["InstanceType"] == "ml.g5.xlarge"
    assert job["StoppingCondition"]["MaxRuntimeInSeconds"] == 7200
    assert job["Environment"]["UDS_REQUIRE_CUDA"] == "1"
    assert set(job["Environment"]) == {"UDS_SECRET_ARN", "UDS_REQUIRE_CUDA", "AWS_DEFAULT_REGION", "WANDB_PROJECT", "WANDB_LOG_MODEL"}


def test_request_rejects_wrong_bucket_or_excess_runtime(tmp_path):
    env = settings()
    env["DATA_S3"] = "s3://elsewhere/uds-summarizer/datasets/run-1/"
    assert subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / 'job.json')], env=env, capture_output=True).returncode != 0
    env = settings()
    env["MAX_RUNTIME_SECONDS"] = "14401"
    assert subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / 'job.json')], env=env, capture_output=True).returncode != 0
