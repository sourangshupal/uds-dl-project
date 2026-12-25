import argparse
import json
import sys

import boto3
from botocore.exceptions import ClientError

REGION = "us-east-1"
ACCOUNT_ID = "685057748560"

ENDPOINT_NAME = "uds-summarizer-endpoint"
MODEL_NAME = "uds-summarizer-model"
ENDPOINT_CONFIG_NAME = "uds-summarizer-config"
ROLE_NAME = "uds-summarizer-sagemaker-execution"
ROLE_ARN = f"arn:aws:iam::{ACCOUNT_ID}:role/{ROLE_NAME}"
INSTANCE_TYPE = "ml.g4dn.xlarge"

MODEL_S3_URI = (
    "s3://sagemaker-us-east-1-685057748560/uds-summarizer/jobs/"
    "uds-50587752661-1/output/uds-50587752661-1/output/model.tar.gz"
)
DLC_IMAGE = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "pytorch-inference:2.6.0-gpu-py312-cu124-ubuntu22.04-sagemaker"
)

UI_SERVICE_NAME = "uds-summarizer-ui"
UI_ECR_REPO = "uds-summarizer-ui"
UI_INSTANCE_ROLE_NAME = "uds-summarizer-ui-instance"
UI_ACCESS_ROLE_NAME = "uds-summarizer-ui-access"


def client(name: str):
    return boto3.client(name, region_name=REGION)


def _is_code(exc: ClientError, code: str) -> bool:
    return exc.response.get("Error", {}).get("Code") == code


def ensure_role(iam) -> str:
    try:
        iam.get_role(RoleName=ROLE_NAME)
        return ROLE_ARN
    except ClientError as e:
        if not _is_code(e, "NoSuchEntity"):
            raise
    trust = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "sagemaker.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": "s3:GetObject",
                "Resource": MODEL_S3_URI,
            },
            {
                "Effect": "Allow",
                "Action": [
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "logs:DescribeLogStreams",
                ],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": [
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                "Resource": "arn:aws:ecr:us-east-1:763104351884:repository/pytorch-inference",
            },
        ],
    }
    try:
        iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(trust))
        iam.put_role_policy(
            RoleName=ROLE_NAME,
            PolicyName="uds-summarizer-endpoint",
            PolicyDocument=json.dumps(policy),
        )
    except ClientError as e:
        if not _is_code(e, "EntityAlreadyExists"):
            raise
    return ROLE_ARN


def delete_role(iam) -> None:
    try:
        iam.delete_role_policy(RoleName=ROLE_NAME, PolicyName="uds-summarizer-endpoint")
    except ClientError as e:
        if not _is_code(e, "NoSuchEntity"):
            raise
    try:
        iam.delete_role(RoleName=ROLE_NAME)
    except ClientError as e:
        if not _is_code(e, "NoSuchEntity"):
            raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="summarizer-endpoint")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "stop", "status", "invoke", "destroy-all", "deploy-ui"):
        sub.add_parser(name)
    args = parser.parse_args(argv)
    print(f"'{args.command}' is not implemented yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
