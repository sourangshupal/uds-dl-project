import pytest
from botocore.exceptions import ClientError

from summarizer.serving import deploy


SERVICE_ARN = f"arn:aws:ecs:us-east-1:{deploy.ACCOUNT_ID}:service/default/uds-summarizer-ui"
ENDPOINT = "https://ng-abc123.ecs.us-east-1.on.aws"


class FakeIam:
    def __init__(self, existing=()):
        self.existing = set(existing)
        self.created = []
        self.inline_policies = {}
        self.managed = {}
        self.deleted = []

    def get_role(self, RoleName):
        if RoleName not in self.existing:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "GetRole")
        return {"Role": {"Arn": f"arn:aws:iam::{deploy.ACCOUNT_ID}:role/{RoleName}"}}

    def create_role(self, RoleName, AssumeRolePolicyDocument):
        self.created.append(RoleName)
        self.existing.add(RoleName)

    def put_role_policy(self, RoleName, PolicyName, PolicyDocument):
        import json
        self.inline_policies[RoleName] = json.loads(PolicyDocument)

    def attach_role_policy(self, RoleName, PolicyArn):
        self.managed.setdefault(RoleName, []).append(PolicyArn)

    def delete_role_policy(self, RoleName, PolicyName):
        if RoleName not in self.existing:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRolePolicy")

    def detach_role_policy(self, RoleName, PolicyArn):
        pass

    def delete_role(self, RoleName):
        if RoleName not in self.existing:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRole")
        self.deleted.append(RoleName)
        self.existing.discard(RoleName)


class FakeEcr:
    def __init__(self, exists=True):
        self.exists = exists
        self.created_repo = None
        self.deleted_repo = None

    def create_repository(self, repositoryName):
        if self.exists:
            raise ClientError({"Error": {"Code": "RepositoryAlreadyExistsException",
                                         "Message": "exists"}}, "CreateRepository")
        self.created_repo = repositoryName
        self.exists = True

    def delete_repository(self, repositoryName, force=False):
        if not self.exists:
            raise ClientError({"Error": {"Code": "RepositoryNotFoundException",
                                         "Message": "nope"}}, "DeleteRepository")
        self.deleted_repo = repositoryName
        self.exists = False


class FakeEcsExpress:
    def __init__(self, exists=False, active=True):
        self.exists = exists
        self.active = active
        self.created = None
        self.deleted = False
        self.describe_calls = 0

    def __init__(self, exists=False, active=True):
        self.exists = exists
        self.active = active
        self.created = None
        self.updated = None
        self.deleted = False
        self.describe_calls = 0
        self.current_image = deploy.UI_IMAGE_URI

    def describe_express_gateway_service(self, serviceArn, include=None):
        self.describe_calls += 1
        if not self.exists:
            raise ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": "nope"}},
                              "DescribeExpressGatewayService")
        status = {"statusCode": "ACTIVE" if self.active else "INACTIVE",
                  "statusReason": "" if self.active else "creating"}
        configs = [{"ingressPaths": [{"accessType": "public", "endpoint": ENDPOINT}],
                    "primaryContainer": {"image": self.current_image}}] if self.active else []
        return {"service": {"serviceArn": serviceArn, "serviceName": deploy.UI_SERVICE_NAME,
                            "status": status, "activeConfigurations": configs}}

    def update_express_gateway_service(self, **kwargs):
        self.updated = kwargs
        self.current_image = kwargs["primaryContainer"]["image"]

    def create_express_gateway_service(self, **kwargs):
        self.created = kwargs
        self.exists = True
        return {"service": {"serviceArn": SERVICE_ARN, "serviceName": deploy.UI_SERVICE_NAME}}

    def delete_express_gateway_service(self, serviceArn):
        self.deleted = True
        self.exists = False
        return {"service": {"serviceArn": serviceArn}}


def test_deploy_ui_creates_service_and_returns_endpoint():
    ecs, iam, ecr = FakeEcsExpress(), FakeIam(), FakeEcr(exists=True)
    url = deploy.deploy_ui(ecs, iam, ecr)
    assert ecs.created["serviceName"] == deploy.UI_SERVICE_NAME
    container = ecs.created["primaryContainer"]
    assert container["image"] == deploy.UI_IMAGE_URI
    assert container["containerPort"] == 8501
    env = {e["name"]: e["value"] for e in container["environment"]}
    assert env["SAGEMAKER_ENDPOINT_NAME"] == deploy.ENDPOINT_NAME
    assert url == ENDPOINT
    # roles ensured with the right managed policies
    assert "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy" in \
        iam.managed["uds-summarizer-ui-execution"]
    assert "arn:aws:iam::aws:policy/service-role/AmazonECSInfrastructureRoleforExpressGatewayServices" in \
        iam.managed["uds-summarizer-ui-infrastructure"]


def test_deploy_ui_idempotent_when_active():
    ecs = FakeEcsExpress(exists=True, active=True)
    url = deploy.deploy_ui(ecs, FakeIam(existing=("uds-summarizer-ui-execution",)), FakeEcr(exists=True))
    assert ecs.created is None
    assert url == ENDPOINT


def test_task_role_policy_scoped_to_invoke():
    iam = FakeIam()
    deploy.ensure_ui_task_role(iam)
    stmt = iam.inline_policies["uds-summarizer-ui-task"]["Statement"][0]
    assert stmt["Resource"] == deploy.ENDPOINT_ARN
    assert "sagemaker:InvokeEndpoint" in stmt["Action"]


def test_deploy_ui_updates_image_in_place():
    ecs = FakeEcsExpress(exists=True, active=True)
    ecs.current_image = "old-image:latest"
    url = deploy.deploy_ui(ecs, FakeIam(existing=("uds-summarizer-ui-execution",)), FakeEcr(exists=True))
    assert ecs.updated is not None
    assert ecs.updated["serviceArn"] == SERVICE_ARN
    assert ecs.updated["primaryContainer"]["image"] == deploy.UI_IMAGE_URI
    assert url == ENDPOINT


def test_destroy_all_now_includes_ui():
    sm = _FakeSageMaker(endpoint_exists=True)
    iam = FakeIam(existing=(deploy.ROLE_NAME, "uds-summarizer-ui-execution",
                            "uds-summarizer-ui-task", "uds-summarizer-ui-infrastructure"))
    ecs, ecr = FakeEcsExpress(exists=True), FakeEcr(exists=True)
    deleted = deploy.destroy_all(sm, iam, ecs=ecs, ecr=ecr)
    assert ecs.deleted
    assert ecr.deleted_repo
    assert "uds-summarizer-ui-execution" in iam.deleted
    assert any("uds-summarizer-ui" in d for d in deleted)


class _FakeSageMaker:
    def __init__(self, endpoint_exists=True):
        self.endpoint_exists = endpoint_exists
        self.endpoint_status = "InService"
        self.config_exists = True
        self.model_exists = True
        self._delete_polls = 0

    def _validation(self, op):
        return ClientError({"Error": {"Code": "ValidationException", "Message": "not found"}}, op)

    def describe_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise self._validation("DescribeEndpoint")
        if self.endpoint_status == "Deleting":
            self._delete_polls += 1
            if self._delete_polls >= 2:
                self.endpoint_exists = False
                raise self._validation("DescribeEndpoint")
        return {"EndpointStatus": self.endpoint_status}

    def delete_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise self._validation("DeleteEndpoint")
        self.endpoint_status = "Deleting"

    def describe_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise self._validation("DescribeEndpointConfig")
        return {}

    def delete_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise self._validation("DeleteEndpointConfig")
        self.config_exists = False

    def describe_model(self, ModelName):
        if not self.model_exists:
            raise self._validation("DescribeModel")
        return {"PrimaryContainer": {"ModelDataUrl": deploy.MODEL_S3_URI, "Image": deploy.DLC_IMAGE}}

    def delete_model(self, ModelName):
        if not self.model_exists:
            raise self._validation("DeleteModel")
        self.model_exists = False


def test_deploy_ui_honors_image_tag():
    ecs = FakeEcsExpress()
    iam = FakeIam()
    url = deploy.deploy_ui(ecs, iam, FakeEcr(exists=True), image_tag="v2-amd64")
    assert ecs.created["primaryContainer"]["image"].endswith(":v2-amd64")
    assert url == ENDPOINT
