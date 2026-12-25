import argparse
import io
import json
import sys
import tarfile
import time
from pathlib import Path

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

SAGEMAKER_SOURCE_S3_URI = (
    "s3://sagemaker-us-east-1-685057748560/uds-summarizer/serving/sourcedir.tar.gz"
)
SOURCE_BUCKET = "sagemaker-us-east-1-685057748560"
SOURCE_KEY = "uds-summarizer/serving/sourcedir.tar.gz"


def _split_s3_uri(uri: str) -> tuple[str, str]:
    rest = uri.removeprefix("s3://")
    bucket, _, key = rest.partition("/")
    return bucket, key


def upload_sourcedir(s3) -> None:
    """Bundle the serving code (flat layout, as the container imports it) and upload."""
    package_root = Path(__file__).resolve().parent.parent
    files = {
        "inference.py": package_root / "serving" / "inference.py",
        "predictor.py": package_root / "inference" / "predictor.py",
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for arcname, path in files.items():
            tar.add(path, arcname=arcname)
    buf.seek(0)
    s3.put_object(Bucket=SOURCE_BUCKET, Key=SOURCE_KEY, Body=buf)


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


def _already_exists(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") == "ValidationException" and \
        "already exists" in exc.response.get("Error", {}).get("Message", "").lower()


def start(sagemaker, iam, s3=None, wait: bool = True) -> str:
    ensure_role(iam)
    try:
        sagemaker.describe_endpoint(EndpointName=ENDPOINT_NAME)
        return "exists"
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
    if s3 is None:
        s3 = client("s3")
    upload_sourcedir(s3)
    try:
        sagemaker.create_model(
            ModelName=MODEL_NAME,
            PrimaryContainer={
                "Image": DLC_IMAGE,
                "ModelDataUrl": MODEL_S3_URI,
                "Mode": "SingleModel",
                "Environment": {
                    "SAGEMAKER_PROGRAM": "inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": SAGEMAKER_SOURCE_S3_URI,
                },
            },
            ExecutionRoleArn=ROLE_ARN,
        )
    except ClientError as e:
        if not _already_exists(e):
            raise
    try:
        sagemaker.create_endpoint_config(
            EndpointConfigName=ENDPOINT_CONFIG_NAME,
            ProductionVariants=[{
                "VariantName": "AllTraffic",
                "ModelName": MODEL_NAME,
                "InstanceType": INSTANCE_TYPE,
                "InitialInstanceCount": 1,
            }],
        )
    except ClientError as e:
        if not _already_exists(e):
            raise
    sagemaker.create_endpoint(EndpointName=ENDPOINT_NAME, EndpointConfigName=ENDPOINT_CONFIG_NAME)
    if not wait:
        return "creating"
    deadline = time.monotonic() + 15 * 60
    while True:
        state = sagemaker.describe_endpoint(EndpointName=ENDPOINT_NAME)["EndpointStatus"]
        if state == "InService":
            return "in-service"
        if state in ("Failed", "DeleteFailed"):
            raise RuntimeError(f"Endpoint entered {state} state")
        if time.monotonic() > deadline:
            raise TimeoutError("Endpoint did not reach InService within 15 minutes")
        time.sleep(30)


def stop(sagemaker) -> str:
    try:
        sagemaker.delete_endpoint(EndpointName=ENDPOINT_NAME)
        return "deleted"
    except ClientError as e:
        if _is_code(e, "ValidationException"):
            return "absent"
        raise


def status(sagemaker) -> dict:
    info = {"endpoint": None, "model_s3_uri": None, "instance_type": None}
    try:
        info["endpoint"] = sagemaker.describe_endpoint(EndpointName=ENDPOINT_NAME)["EndpointStatus"]
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
    try:
        config = sagemaker.describe_endpoint_config(EndpointConfigName=ENDPOINT_CONFIG_NAME)
        info["instance_type"] = config["ProductionVariants"][0]["InstanceType"]
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
    models = sagemaker.list_models().get("Models", [])
    for model in models:
        if model.get("ModelName") == MODEL_NAME:
            info["model_s3_uri"] = model.get("PrimaryContainer", {}).get("ModelDataUrl")
            break
    return info


class EndpointStoppedError(RuntimeError):
    """The SageMaker endpoint does not exist or is not in service."""


_STOPPED_CODES = ("ValidationException", "EndpointNotFoundException", "ResourceNotFound")


def invoke(runtime, text: str, endpoint: str = ENDPOINT_NAME) -> dict:
    if len(text) > 100_000:
        raise ValueError(f"Text exceeds the maximum of {100_000:,} characters")
    try:
        response = runtime.invoke_endpoint(
            EndpointName=endpoint,
            ContentType="application/json",
            Body=json.dumps({"text": text}),
        )
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in _STOPPED_CODES:
            raise EndpointStoppedError(
                f"Endpoint '{endpoint}' is not in service. Run: uv run summarizer-endpoint start"
            ) from e
        raise
    return json.loads(response["Body"].read())


def destroy_all(sagemaker, iam, apprunner=None, ecr=None) -> list[str]:
    deleted: list[str] = []
    if apprunner is not None:
        try:
            apprunner.delete_service(ServiceArn=_service_arn(apprunner))
            deleted.append(UI_SERVICE_NAME)
        except ClientError as e:
            if not _is_code(e, "ResourceNotFoundException"):
                raise
    state = stop(sagemaker)
    if state == "deleted":
        deleted.append(ENDPOINT_NAME)
    try:
        sagemaker.delete_endpoint_config(EndpointConfigName=ENDPOINT_CONFIG_NAME)
        deleted.append(ENDPOINT_CONFIG_NAME)
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
    try:
        sagemaker.delete_model(ModelName=MODEL_NAME)
        deleted.append(MODEL_NAME)
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
    iam_role = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"] if _role_exists(iam) else None
    if iam_role:
        delete_role(iam)
        deleted.append(ROLE_NAME)
    if ecr is not None:
        try:
            ecr.delete_repository(RepositoryName=UI_ECR_REPO, Force=True)
            deleted.append(UI_ECR_REPO)
        except ClientError as e:
            if not _is_code(e, "RepositoryNotFoundException"):
                raise
    return deleted


def _role_exists(iam) -> bool:
    try:
        iam.get_role(RoleName=ROLE_NAME)
        return True
    except ClientError as e:
        if _is_code(e, "NoSuchEntity"):
            return False
        raise


def _service_arn(apprunner) -> str:
    return f"arn:aws:apprunner:us-east-1:{ACCOUNT_ID}:service/{UI_SERVICE_NAME}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="summarizer-endpoint")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "stop", "status", "destroy-all", "deploy-ui"):
        sub.add_parser(name)
    invoke_parser = sub.add_parser("invoke")
    group = invoke_parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--text-file")
    args = parser.parse_args(argv)
    if args.command == "start":
        print(start(client("sagemaker"), client("iam")))
    elif args.command == "stop":
        print(stop(client("sagemaker")))
    elif args.command == "status":
        for key, value in status(client("sagemaker")).items():
            print(f"{key}: {value}")
    elif args.command == "invoke":
        text = args.text if args.text is not None else Path(args.text_file).read_text()
        try:
            result = invoke(client("sagemaker-runtime"), text)
        except EndpointStoppedError as e:
            print(e, file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
    else:
        deleted = destroy_all(client("sagemaker"), client("iam"),
                              apprunner=client("apprunner"), ecr=client("ecr"))
        for name in deleted:
            print(f"deleted: {name}")
        if not deleted:
            print("nothing to destroy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
