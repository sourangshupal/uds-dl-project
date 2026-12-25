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
MODEL_S3_ARN = (
    "arn:aws:s3:::sagemaker-us-east-1-685057748560/uds-summarizer/jobs/"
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
UI_INSTANCE_ROLE_ARN = f"arn:aws:iam::{ACCOUNT_ID}:role/{UI_INSTANCE_ROLE_NAME}"
UI_ACCESS_ROLE_ARN = f"arn:aws:iam::{ACCOUNT_ID}:role/{UI_ACCESS_ROLE_NAME}"
ENDPOINT_ARN = f"arn:aws:sagemaker:{REGION}:{ACCOUNT_ID}:endpoint/{ENDPOINT_NAME}"
UI_IMAGE_URI = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/{UI_ECR_REPO}:latest"
UI_INSTANCE_POLICY_NAME = "uds-summarizer-ui-instance"
UI_ACCESS_POLICY_NAME = "uds-summarizer-ui-access"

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
                "Resource": "arn:aws:ecr:us-east-1:763104351884:repository/pytorch-inference",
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


def ensure_ui_instance_role(iam) -> str:
    policy = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Action": ["sagemaker:InvokeEndpoint", "sagemaker:DescribeEndpoint"],
            "Resource": ENDPOINT_ARN,
        }],
    }
    return _ensure_trusted_role(iam, UI_INSTANCE_ROLE_NAME, "tasks.apprunner.amazonaws.com",
                                policy, UI_INSTANCE_POLICY_NAME)


def ensure_ui_access_role(iam) -> str:
    policy = {
        "Version": "2012-10-17",
        "Statement": [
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
                "Resource": f"arn:aws:ecr:{REGION}:{ACCOUNT_ID}:repository/{UI_ECR_REPO}",
            },
        ],
    }
    return _ensure_trusted_role(iam, UI_ACCESS_ROLE_NAME, "build.apprunner.amazonaws.com",
                                policy, UI_ACCESS_POLICY_NAME)


def _ensure_trusted_role(iam, role_name: str, trust_service: str, policy: dict, policy_name: str) -> str:
    if _role_exists(iam, role_name):
        return f"arn:aws:iam::{ACCOUNT_ID}:role/{role_name}"
    trust = {
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": trust_service},
            "Action": "sts:AssumeRole",
        }],
    }
    try:
        iam.create_role(RoleName=role_name, AssumeRolePolicyDocument=json.dumps(trust))
        iam.put_role_policy(RoleName=role_name, PolicyName=policy_name, PolicyDocument=json.dumps(policy))
    except ClientError as e:
        if not _is_code(e, "EntityAlreadyExists"):
            raise
    return f"arn:aws:iam::{ACCOUNT_ID}:role/{role_name}"


def _find_service_arn(apprunner):
    for service in apprunner.list_services().get("ServiceSummaryList", []):
        if service.get("ServiceName") == UI_SERVICE_NAME:
            return service["ServiceArn"]
    return None


def deploy_ui(ecr, apprunner, iam) -> str:
    instance_role = ensure_ui_instance_role(iam)
    access_role = ensure_ui_access_role(iam)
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
    arn = _find_service_arn(apprunner)
    if arn:
        return apprunner.describe_service(ServiceArn=arn)["Service"]["ServiceUrl"]
    response = apprunner.create_service(
        ServiceName=UI_SERVICE_NAME,
        SourceConfiguration={
            "AuthenticationConfiguration": {"AccessRoleArn": access_role},
            "AutoDeploymentsEnabled": False,
            "ImageRepository": {
                "ImageIdentifier": UI_IMAGE_URI,
                "ImageRepositoryType": "ECR",
                "ImageConfiguration": {
                    "Port": "8501",
                    "RuntimeEnvironmentVariables": {
                        "SAGEMAKER_ENDPOINT_NAME": ENDPOINT_NAME,
                    },
                    "StartCommand": ("streamlit run src/summarizer/ui/streamlit_app.py "
                                     "--server.port 8501 --server.address 0.0.0.0"),
                },
            },
        },
        InstanceConfiguration={
            "Cpu": "0.25 vCPU",
            "Memory": "0.5 GB",
            "InstanceRoleArn": instance_role,
        },
        HealthCheckConfiguration={
            "Protocol": "HTTP",
            "Path": "/",
            "Interval": 20,
            "Timeout": 5,
            "HealthyThreshold": 1,
            "UnhealthyThreshold": 5,
        },
    )
    arn = response["Service"]["ServiceArn"]
    deadline = time.monotonic() + 10 * 60
    while True:
        service = apprunner.describe_service(ServiceArn=arn)["Service"]
        if service["Status"] == "RUNNING":
            return service["ServiceUrl"]
        if service["Status"] in ("CREATE_FAILED", "DELETE_FAILED"):
            raise RuntimeError(f"App Runner service entered {service['Status']} state")
        if time.monotonic() > deadline:
            raise TimeoutError("App Runner service did not reach RUNNING within 10 minutes")
        time.sleep(10)


def _already_exists(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") == "ValidationException" and \
        "already exist" in exc.response.get("Error", {}).get("Message", "").lower()


def start(sagemaker, iam, s3=None, wait: bool = True) -> str:
    ensure_role(iam)
    try:
        existing = sagemaker.describe_endpoint(EndpointName=ENDPOINT_NAME)
        if existing["EndpointStatus"] not in ("Failed", "DeleteFailed"):
            return "exists"
        sagemaker.delete_endpoint(EndpointName=ENDPOINT_NAME)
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
        service_arn = _find_service_arn(apprunner)
        if service_arn:
            apprunner.delete_service(ServiceArn=service_arn)
            deleted.append(UI_SERVICE_NAME)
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
    for role_name, policy_name in ((UI_INSTANCE_ROLE_NAME, UI_INSTANCE_POLICY_NAME),
                                   (UI_ACCESS_ROLE_NAME, UI_ACCESS_POLICY_NAME)):
        if _role_exists(iam, role_name):
            delete_role(iam, role_name, policy_name)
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
        print(deploy_ui(client("ecr"), client("apprunner"), client("iam")))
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
