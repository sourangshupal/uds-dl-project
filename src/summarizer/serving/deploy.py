import argparse
import json
import sys
import time
from pathlib import Path

import boto3
from botocore.config import Config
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
    "s3://sagemaker-us-east-1-685057748560/uds-summarizer/serving/"
    "model-with-code.tar.gz"
)
MODEL_S3_ARN = (
    "arn:aws:s3:::sagemaker-us-east-1-685057748560/uds-summarizer/serving/"
    "model-with-code.tar.gz"
)
DLC_IMAGE = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "huggingface-pytorch-inference:2.6.0-transformers4.51.3-gpu-py312-cu124-ubuntu22.04-v2.3"
)
DLC_REPO_ARN = (
    "arn:aws:ecr:us-east-1:763104351884:repository/huggingface-pytorch-inference"
)

UI_SERVICE_NAME = "uds-summarizer-ui"
UI_STACK_NAME = "uds-summarizer-ui"
UI_ECR_REPO = "uds-summarizer-ui"
UI_INSTANCE_ROLE_NAME = "uds-summarizer-ui-instance"
UI_ACCESS_ROLE_NAME = "uds-summarizer-ui-access"
ENDPOINT_ARN = f"arn:aws:sagemaker:{REGION}:{ACCOUNT_ID}:endpoint/{ENDPOINT_NAME}"
UI_IMAGE_URI = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/{UI_ECR_REPO}:latest"


def client(name: str):
    if name == "sagemaker-runtime":
        return boto3.client(name, region_name=REGION,
                            config=Config(connect_timeout=30, read_timeout=600))
    return boto3.client(name, region_name=REGION)


def _is_code(exc: ClientError, code: str) -> bool:
    return exc.response.get("Error", {}).get("Code") == code


def ensure_role(iam) -> str:
    try:
        iam.get_role(RoleName=ROLE_NAME)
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
        try:
            iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(trust))
        except ClientError as e:
            if not _is_code(e, "EntityAlreadyExists"):
                raise
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": "s3:GetObject",
                "Resource": MODEL_S3_ARN,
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
                "Action": "ecr:GetAuthorizationToken",
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": [
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                "Resource": DLC_REPO_ARN,
            },
        ],
    }
    # Upsert: the role may already exist from a partial run that failed before policy attach.
    iam.put_role_policy(
        RoleName=ROLE_NAME,
        PolicyName="uds-summarizer-endpoint",
        PolicyDocument=json.dumps(policy),
    )
    return ROLE_ARN


def delete_role(iam, role_name: str = ROLE_NAME, policy_name: str = "uds-summarizer-endpoint") -> None:
    try:
        iam.delete_role_policy(RoleName=role_name, PolicyName=policy_name)
    except ClientError as e:
        if not _is_code(e, "NoSuchEntity"):
            raise
    try:
        iam.delete_role(RoleName=role_name)
    except ClientError as e:
        if not _is_code(e, "NoSuchEntity"):
            raise


def _role_exists(iam, role_name: str = ROLE_NAME) -> bool:
    try:
        iam.get_role(RoleName=role_name)
        return True
    except ClientError as e:
        if _is_code(e, "NoSuchEntity"):
            return False
        raise


def _ecs_tasks_trust() -> dict:
    return {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "ecs-tasks.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }


def _ui_template() -> dict:
    return {
        "AWSTemplateFormatVersion": "2010-09-09",
        "Resources": {
            "TaskExecutionRole": {
                "Type": "AWS::IAM::Role",
                "Properties": {
                    "RoleName": "uds-summarizer-ui-execution",
                    "AssumeRolePolicyDocument": _ecs_tasks_trust(),
                    "ManagedPolicyArns": [
                        "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
                    ],
                },
            },
            "TaskRole": {
                "Type": "AWS::IAM::Role",
                "Properties": {
                    "RoleName": "uds-summarizer-ui-task",
                    "AssumeRolePolicyDocument": _ecs_tasks_trust(),
                    "Policies": [{
                        "PolicyName": "uds-summarizer-ui-task",
                        "PolicyDocument": {
                            "Version": "2012-10-17",
                            "Statement": [{
                                "Effect": "Allow",
                                "Action": ["sagemaker:InvokeEndpoint", "sagemaker:DescribeEndpoint"],
                                "Resource": ENDPOINT_ARN,
                            }],
                        },
                    }],
                },
            },
            "InfrastructureRole": {
                "Type": "AWS::IAM::Role",
                "Properties": {
                    "RoleName": "uds-summarizer-ui-infrastructure",
                    "AssumeRolePolicyDocument": {
                        "Version": "2012-10-17",
                        "Statement": [{
                            "Effect": "Allow",
                            "Principal": {"Service": "ecs.amazonaws.com"},
                            "Action": "sts:AssumeRole",
                        }],
                    },
                    "ManagedPolicyArns": [
                        "arn:aws:iam::aws:policy/service-role/"
                        "AmazonECSInfrastructureRoleforExpressGatewayServices"
                    ],
                },
            },
            "ExpressService": {
                "Type": "AWS::ECS::ExpressGatewayService",
                "Properties": {
                    "ServiceName": UI_SERVICE_NAME,
                    "PrimaryContainer": {
                        "Image": UI_IMAGE_URI,
                        "ContainerPort": 8501,
                        "Environment": [
                            {"Name": "SAGEMAKER_ENDPOINT_NAME", "Value": ENDPOINT_NAME},
                        ],
                    },
                    "ExecutionRoleArn": {"Fn::GetAtt": ["TaskExecutionRole", "Arn"]},
                    "TaskRoleArn": {"Fn::GetAtt": ["TaskRole", "Arn"]},
                    "InfrastructureRoleArn": {"Fn::GetAtt": ["InfrastructureRole", "Arn"]},
                    "HealthCheckPath": "/",
                    "Cpu": "256",
                    "Memory": "512",
                },
            },
        },
        "Outputs": {
            "Endpoint": {"Value": {"Fn::GetAtt": ["ExpressService", "Endpoint"]}},
        },
    }


def _stack_endpoint(stack: dict) -> str:
    for output in stack.get("Outputs", []):
        if output.get("OutputKey") == "Endpoint":
            return output["OutputValue"]
    raise RuntimeError(f"stack output 'Endpoint' missing: {stack}")


def deploy_ui(cloudformation, ecr) -> str:
    try:
        ecr.create_repository(repositoryName=UI_ECR_REPO)
        print(f"created ECR repository {UI_ECR_REPO}")
    except ClientError as e:
        if not _is_code(e, "RepositoryAlreadyExistsException"):
            raise
    registry = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com"
    print("Build and push the UI image, then re-run this command:")
    print(f"  docker build -f docker/Dockerfile.ui -t {UI_IMAGE_URI} .")
    print(f"  aws ecr get-login-password --region {REGION} | docker login --username AWS --password-stdin {registry}")
    print(f"  docker push {UI_IMAGE_URI}")
    try:
        stack = cloudformation.describe_stacks(StackName=UI_STACK_NAME)["Stacks"][0]
        if stack["StackStatus"] in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
            return _stack_endpoint(stack)
        if stack["StackStatus"] in ("CREATE_IN_PROGRESS", "UPDATE_IN_PROGRESS",
                                    "REVIEW_IN_PROGRESS", "UPDATE_COMPLETE_CLEANUP_IN_PROGRESS"):
            _wait_for_stack(cloudformation)
            stack = cloudformation.describe_stacks(StackName=UI_STACK_NAME)["Stacks"][0]
            return _stack_endpoint(stack)
        cloudformation.delete_stack(StackName=UI_STACK_NAME)
        _wait_for_stack(cloudformation, gone=True)
    except ClientError as e:
        if not _is_code(e, "ValidationError"):
            raise
    cloudformation.create_stack(
        StackName=UI_STACK_NAME,
        TemplateBody=json.dumps(_ui_template()),
        Capabilities=["CAPABILITY_NAMED_IAM"],
    )
    _wait_for_stack(cloudformation)
    stack = cloudformation.describe_stacks(StackName=UI_STACK_NAME)["Stacks"][0]
    return _stack_endpoint(stack)


def _wait_for_stack(cloudformation, gone: bool = False, timeout_seconds: int = 45 * 60) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            stack = cloudformation.describe_stacks(StackName=UI_STACK_NAME)["Stacks"][0]
        except ClientError as e:
            if gone and _is_code(e, "ValidationError"):
                return
            raise
        if not gone:
            status = stack["StackStatus"]
            if status in ("CREATE_COMPLETE", "UPDATE_COMPLETE"):
                return
            if status.endswith("_FAILED") or status == "ROLLBACK_COMPLETE":
                raise RuntimeError(f"CloudFormation stack entered {status} state")
        if time.monotonic() > deadline:
            raise TimeoutError(f"stack did not reach desired state within {timeout_seconds}s")
        time.sleep(10)


def _already_exists(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") == "ValidationException" and \
        "already exist" in exc.response.get("Error", {}).get("Message", "").lower()


def _wait_endpoint_gone(sagemaker, timeout_seconds: int = 600) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            sagemaker.describe_endpoint(EndpointName=ENDPOINT_NAME)
        except ClientError as e:
            if _is_code(e, "ValidationException"):
                return
            raise
        if time.monotonic() > deadline:
            raise TimeoutError(f"endpoint did not delete within {timeout_seconds}s")
        time.sleep(5)


def start(sagemaker, iam, wait: bool = True) -> str:
    ensure_role(iam)
    model_changed = False
    try:
        model = sagemaker.describe_model(ModelName=MODEL_NAME)
        container = model.get("PrimaryContainer", {})
        if container.get("ModelDataUrl") != MODEL_S3_URI or container.get("Image") != DLC_IMAGE:
            sagemaker.delete_model(ModelName=MODEL_NAME)
            model_changed = True
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
        model_changed = True
    try:
        sagemaker.create_model(
            ModelName=MODEL_NAME,
            PrimaryContainer={
                "Image": DLC_IMAGE,
                "ModelDataUrl": MODEL_S3_URI,
                "Mode": "SingleModel",
                "Environment": {"SAGEMAKER_PROGRAM": "inference.py"},
            },
            ExecutionRoleArn=ROLE_ARN,
        )
    except ClientError as e:
        if not _already_exists(e):
            raise
    endpoint_exists = False
    healthy = False
    try:
        existing = sagemaker.describe_endpoint(EndpointName=ENDPOINT_NAME)
        endpoint_exists = True
        healthy = existing["EndpointStatus"] not in ("Failed", "DeleteFailed")
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
    if endpoint_exists and healthy and not model_changed:
        return "exists"
    if endpoint_exists:
        sagemaker.delete_endpoint(EndpointName=ENDPOINT_NAME)
        _wait_endpoint_gone(sagemaker)
    if model_changed:
        try:
            sagemaker.delete_endpoint_config(EndpointConfigName=ENDPOINT_CONFIG_NAME)
        except ClientError as e:
            if not _is_code(e, "ValidationException"):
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
    try:
        model = sagemaker.describe_model(ModelName=MODEL_NAME)
        info["model_s3_uri"] = model.get("PrimaryContainer", {}).get("ModelDataUrl")
    except ClientError as e:
        if not _is_code(e, "ValidationException"):
            raise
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
    payload = json.loads(response["Body"].read())
    # TorchServe serializes output_fn's (body, content_type) tuple as a JSON pair
    if isinstance(payload, list) and len(payload) == 2 and isinstance(payload[0], str):
        return json.loads(payload[0])
    return payload


def destroy_all(sagemaker, iam, cloudformation=None, ecr=None) -> list[str]:
    deleted: list[str] = []
    if cloudformation is not None:
        try:
            cloudformation.describe_stacks(StackName=UI_STACK_NAME)
            cloudformation.delete_stack(StackName=UI_STACK_NAME)
            deleted.append(UI_STACK_NAME)
        except ClientError as e:
            if not _is_code(e, "ValidationError"):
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
    if _role_exists(iam):
        delete_role(iam)
        deleted.append(ROLE_NAME)
    for role_name in (UI_INSTANCE_ROLE_NAME, UI_ACCESS_ROLE_NAME):
        if _role_exists(iam, role_name):
            delete_role(iam, role_name, role_name)
            deleted.append(role_name)
    if ecr is not None:
        try:
            ecr.delete_repository(repositoryName=UI_ECR_REPO, force=True)
            deleted.append(UI_ECR_REPO)
        except ClientError as e:
            if not _is_code(e, "RepositoryNotFoundException"):
                raise
    return deleted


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
    elif args.command == "deploy-ui":
        print(deploy_ui(client("cloudformation"), client("ecr")))
    else:
        deleted = destroy_all(client("sagemaker"), client("iam"),
                              cloudformation=client("cloudformation"), ecr=client("ecr"))
        for name in deleted:
            print(f"deleted: {name}")
        if not deleted:
            print("nothing to destroy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
