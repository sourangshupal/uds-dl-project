import argparse
import json
import os
import sys
import time
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


REGION = _env("SAGEMAKER_REGION", "us-east-1")
ACCOUNT_ID = _env("AWS_ACCOUNT_ID", "685057748560")

ENDPOINT_NAME = _env("SAGEMAKER_ENDPOINT_NAME", "uds-summarizer-endpoint")
MODEL_NAME = _env("SAGEMAKER_MODEL_NAME", "uds-summarizer-model")
ENDPOINT_CONFIG_NAME = _env("SAGEMAKER_ENDPOINT_CONFIG_NAME", "uds-summarizer-config")
ROLE_NAME = _env("SAGEMAKER_ROLE_NAME", "uds-summarizer-sagemaker-execution")
ROLE_ARN = _env("SAGEMAKER_ROLE_ARN", f"arn:aws:iam::{ACCOUNT_ID}:role/{ROLE_NAME}")
INSTANCE_TYPE = _env("SAGEMAKER_INSTANCE_TYPE", "ml.g4dn.xlarge")

SERVING_BUCKET = _env("SAGEMAKER_SERVING_BUCKET",
                      f"sagemaker-{REGION}-{ACCOUNT_ID}")
SERVING_MODEL_KEY = _env("SERVING_MODEL_S3_KEY",
                         "uds-summarizer/serving/model-with-code.tar.gz")
MODEL_S3_URI = _env("SERVING_MODEL_S3_URI",
                    f"s3://{SERVING_BUCKET}/{SERVING_MODEL_KEY}")
MODEL_S3_ARN = _env("SERVING_MODEL_S3_ARN",
                    f"arn:aws:s3:::{SERVING_BUCKET}/{SERVING_MODEL_KEY}")
DLC_IMAGE = _env(
    "SAGEMAKER_DLC_IMAGE",
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "huggingface-pytorch-inference:2.6.0-transformers4.51.3-gpu-py312-cu124-ubuntu22.04-v2.3",
)
DLC_REPO_ARN = _env(
    "SAGEMAKER_DLC_REPO_ARN",
    "arn:aws:ecr:us-east-1:763104351884:repository/huggingface-pytorch-inference",
)

UI_SERVICE_NAME = _env("SAGEMAKER_UI_SERVICE_NAME", "uds-summarizer-ui")
UI_EXECUTION_ROLE_NAME = _env("SAGEMAKER_UI_EXECUTION_ROLE_NAME",
                              "uds-summarizer-ui-execution")
UI_TASK_ROLE_NAME = _env("SAGEMAKER_UI_TASK_ROLE_NAME", "uds-summarizer-ui-task")
UI_INFRA_ROLE_NAME = _env("SAGEMAKER_UI_INFRA_ROLE_NAME",
                          "uds-summarizer-ui-infrastructure")
UI_ECR_REPO = _env("SAGEMAKER_UI_ECR_REPOSITORY", "uds-summarizer-ui")
UI_INSTANCE_ROLE_NAME = _env("SAGEMAKER_UI_INSTANCE_ROLE_NAME",
                             "uds-summarizer-ui-instance")
UI_ACCESS_ROLE_NAME = _env("SAGEMAKER_UI_ACCESS_ROLE_NAME", "uds-summarizer-ui-access")
ENDPOINT_ARN = (f"arn:aws:sagemaker:{REGION}:{ACCOUNT_ID}:endpoint/{ENDPOINT_NAME}")
def image_uri(tag: str = "latest") -> str:
    return f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/{UI_ECR_REPO}:{tag}"


UI_IMAGE_URI = image_uri()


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


def delete_role(iam, role_name: str = ROLE_NAME, policy_name: str | None = "uds-summarizer-endpoint",
                managed_arns: tuple = ()) -> None:
    if policy_name:
        try:
            iam.delete_role_policy(RoleName=role_name, PolicyName=policy_name)
        except ClientError as e:
            if not _is_code(e, "NoSuchEntity"):
                raise
    for arn in managed_arns:
        try:
            iam.detach_role_policy(RoleName=role_name, PolicyArn=arn)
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


MANAGED_EXEC_ARN = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
MANAGED_INFRA_ARN = (
    "arn:aws:iam::aws:policy/service-role/AmazonECSInfrastructureRoleforExpressGatewayServices"
)


def ensure_ui_execution_role(iam) -> str:
    try:
        if not _role_exists(iam, UI_EXECUTION_ROLE_NAME):
            iam.create_role(RoleName=UI_EXECUTION_ROLE_NAME,
                            AssumeRolePolicyDocument=json.dumps(_ecs_tasks_trust()))
        iam.attach_role_policy(RoleName=UI_EXECUTION_ROLE_NAME, PolicyArn=MANAGED_EXEC_ARN)
    except ClientError as e:
        if not _is_code(e, "EntityAlreadyExists"):
            raise
    return f"arn:aws:iam::{ACCOUNT_ID}:role/{UI_EXECUTION_ROLE_NAME}"


def ensure_ui_task_role(iam) -> str:
    policy = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Action": ["sagemaker:InvokeEndpoint", "sagemaker:DescribeEndpoint"],
            "Resource": ENDPOINT_ARN,
        }],
    }
    try:
        if not _role_exists(iam, UI_TASK_ROLE_NAME):
            iam.create_role(RoleName=UI_TASK_ROLE_NAME,
                            AssumeRolePolicyDocument=json.dumps(_ecs_tasks_trust()))
        iam.put_role_policy(RoleName=UI_TASK_ROLE_NAME, PolicyName=UI_TASK_ROLE_NAME,
                            PolicyDocument=json.dumps(policy))
    except ClientError as e:
        if not _is_code(e, "EntityAlreadyExists"):
            raise
    return f"arn:aws:iam::{ACCOUNT_ID}:role/{UI_TASK_ROLE_NAME}"


def ensure_ui_infra_role(iam) -> str:
    trust = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "ecs.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    }
    try:
        if not _role_exists(iam, UI_INFRA_ROLE_NAME):
            iam.create_role(RoleName=UI_INFRA_ROLE_NAME,
                            AssumeRolePolicyDocument=json.dumps(trust))
        iam.attach_role_policy(RoleName=UI_INFRA_ROLE_NAME, PolicyArn=MANAGED_INFRA_ARN)
    except ClientError as e:
        if not _is_code(e, "EntityAlreadyExists"):
            raise
    return f"arn:aws:iam::{ACCOUNT_ID}:role/{UI_INFRA_ROLE_NAME}"


UI_SERVICE_ARN = f"arn:aws:ecs:{REGION}:{ACCOUNT_ID}:service/default/{UI_SERVICE_NAME}"


def _describe_gateway(ecs) -> dict | None:
    try:
        return ecs.describe_express_gateway_service(serviceArn=UI_SERVICE_ARN)["service"]
    except ClientError as e:
        if _is_code(e, "ResourceNotFoundException"):
            return None
        raise


def _gateway_image(service: dict) -> str | None:
    for config in service.get("activeConfigurations") or []:
        image = (config.get("primaryContainer") or {}).get("image")
        if image:
            return image
    return None


def _primary_container(tag: str = "latest") -> dict:
    return {
        "image": image_uri(tag),
        "containerPort": 8501,
        "environment": [{"name": "SAGEMAKER_ENDPOINT_NAME", "value": ENDPOINT_NAME}],
    }


def _gateway_endpoint(ecs, service_arn: str, timeout_seconds: int = 45 * 60) -> str:
    deadline = time.monotonic() + timeout_seconds
    while True:
        service = ecs.describe_express_gateway_service(serviceArn=service_arn)["service"]
        for config in service.get("activeConfigurations") or []:
            for path in config.get("ingressPaths") or []:
                if path.get("endpoint"):
                    return path["endpoint"]
        status = service.get("status") or {}
        if status.get("statusCode") == "INACTIVE" and not status.get("statusReason"):
            raise RuntimeError(f"express gateway service inactive: {status}")
        if time.monotonic() > deadline:
            raise TimeoutError(f"express service did not expose an endpoint within {timeout_seconds}s")
        time.sleep(15)


def deploy_ui(ecs, iam, ecr, image_tag: str = "latest") -> str:
    execution_role = ensure_ui_execution_role(iam)
    task_role = ensure_ui_task_role(iam)
    infrastructure_role = ensure_ui_infra_role(iam)
    try:
        ecr.create_repository(repositoryName=UI_ECR_REPO)
        print(f"created ECR repository {UI_ECR_REPO}")
    except ClientError as e:
        if not _is_code(e, "RepositoryAlreadyExistsException"):
            raise
    registry = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com"
    uri = image_uri(image_tag)
    print("Build and push the UI image (use a fresh immutable tag per build; Fargate caches by tag),")
    print("then re-run this command with --image-tag:")
    print(f"  docker build --platform linux/amd64 -f docker/Dockerfile.ui -t {uri} .")
    print(f"  aws ecr get-login-password --region {REGION} | docker login --username AWS --password-stdin {registry}")
    print(f"  docker push {uri}")
    existing = _describe_gateway(ecs)
    if existing is not None and _gateway_image(existing) == uri:
        return _gateway_endpoint(ecs, UI_SERVICE_ARN)
    if existing is not None:
        ecs.update_express_gateway_service(
            serviceArn=UI_SERVICE_ARN,
            primaryContainer=_primary_container(image_tag),
        )
        return _gateway_endpoint(ecs, UI_SERVICE_ARN)
    response = ecs.create_express_gateway_service(
        serviceName=UI_SERVICE_NAME,
        executionRoleArn=execution_role,
        taskRoleArn=task_role,
        infrastructureRoleArn=infrastructure_role,
        primaryContainer=_primary_container(image_tag),
    )
    return _gateway_endpoint(ecs, response["service"]["serviceArn"])


def _already_exists(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") == "ValidationException" and \
        "already exist" in exc.response.get("Error", {}).get("Message", "").lower()


def _wait_endpoint_gone(sagemaker, timeout_seconds: int = 20 * 60) -> None:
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
        print("waiting for endpoint deletion...", flush=True)
        time.sleep(30)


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


_STOPPED_CODES = ("ValidationError", "ValidationException",
                  "EndpointNotFoundException", "ResourceNotFound")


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


_RETRY_SLEEP_SECONDS = 10
_NOT_FOUND_MARKERS = ("could not find", "not found", "does not exist")
_CONFLICT_CODES = ("ValidationException", "DeleteConflict", "ResourceInUseException",
                   "ResourceInUse")


def _is_not_found(exc: ClientError) -> bool:
    message = exc.response.get("Error", {}).get("Message", "").lower()
    return any(marker in message for marker in _NOT_FOUND_MARKERS)


def _delete_with_retry(delete_fn, retries: int = 6) -> bool:
    """Delete, treating not-found as success and in-use conflicts as retryable.

    Returns True when a delete actually happened. Raises on any other error.
    """
    for attempt in range(retries):
        try:
            delete_fn()
            return True
        except ClientError as e:
            if _is_not_found(e):
                return False
            code = e.response.get("Error", {}).get("Code")
            if code in _CONFLICT_CODES and attempt < retries - 1:
                time.sleep(_RETRY_SLEEP_SECONDS)
                continue
            raise
    return False


def _wait_gateway_gone(ecs, timeout_seconds: int = 30 * 60) -> None:
    """Wait until the express service no longer exists or serves.

    Service deletion is asynchronous and routinely exceeds 15 minutes. The
    describe API keeps returning an INACTIVE record for a while even after the
    delete has been accepted (and the URL already fails), so INACTIVE with no
    error reason counts as gone; only an ACTIVE record keeps us waiting.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        service = _describe_gateway(ecs)
        if service is None:
            return
        status = service.get("status") or {}
        if status.get("statusCode") == "INACTIVE":
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"express service did not delete within {timeout_seconds}s")
        print("waiting for express service deletion...", flush=True)
        time.sleep(30)


def destroy_all(sagemaker, iam, ecs=None, ecr=None) -> list[str]:
    deleted: list[str] = []
    if ecs is not None and _describe_gateway(ecs) is not None:
        # The delete may already be in flight from an earlier partial run; a
        # fresh delete, an in-flight INACTIVE service, and not-found are all fine.
        # Note: this API reports a missing service as InvalidParameterException
        # ("Resource not found: …"), not ResourceNotFoundException.
        try:
            ecs.delete_express_gateway_service(serviceArn=UI_SERVICE_ARN)
        except ClientError as e:
            if not (_is_code(e, "ResourceNotFoundException") or _is_not_found(e)):
                raise
        deleted.append(UI_SERVICE_NAME)
        _wait_gateway_gone(ecs)
    state = stop(sagemaker)
    if state == "deleted":
        deleted.append(ENDPOINT_NAME)
        _wait_endpoint_gone(sagemaker)
    if _delete_with_retry(lambda: sagemaker.delete_endpoint_config(
            EndpointConfigName=ENDPOINT_CONFIG_NAME)):
        deleted.append(ENDPOINT_CONFIG_NAME)
    if _delete_with_retry(lambda: sagemaker.delete_model(ModelName=MODEL_NAME)):
        deleted.append(MODEL_NAME)
    if _role_exists(iam):
        _delete_with_retry(lambda: delete_role(iam))
        deleted.append(ROLE_NAME)
    ui_roles = (
        (UI_INSTANCE_ROLE_NAME, UI_INSTANCE_ROLE_NAME, ()),
        (UI_ACCESS_ROLE_NAME, UI_ACCESS_ROLE_NAME, ()),
        (UI_EXECUTION_ROLE_NAME, None, (MANAGED_EXEC_ARN,)),
        (UI_TASK_ROLE_NAME, UI_TASK_ROLE_NAME, ()),
        (UI_INFRA_ROLE_NAME, None, (MANAGED_INFRA_ARN,)),
    )
    for role_name, policy_name, managed_arns in ui_roles:
        if _role_exists(iam, role_name):
            _delete_with_retry(lambda rn=role_name, pn=policy_name, ma=managed_arns:
                               delete_role(iam, rn, pn, ma))
            deleted.append(role_name)
    if ecr is not None:
        if _delete_with_retry(lambda: ecr.delete_repository(repositoryName=UI_ECR_REPO,
                                                            force=True)):
            deleted.append(UI_ECR_REPO)
    return deleted


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="summarizer-endpoint")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "stop", "status", "destroy-all"):
        sub.add_parser(name)
    ui_parser = sub.add_parser("deploy-ui")
    ui_parser.add_argument("--image-tag", default="latest")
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
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2))
    elif args.command == "deploy-ui":
        print(deploy_ui(client("ecs"), client("iam"), client("ecr"),
                        image_tag=args.image_tag))
    else:
        deleted = destroy_all(client("sagemaker"), client("iam"),
                              ecs=client("ecs"), ecr=client("ecr"))
        for name in deleted:
            print(f"deleted: {name}")
        if not deleted:
            print("nothing to destroy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
