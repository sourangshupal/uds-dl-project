import json

import pytest
from botocore.exceptions import ClientError

from summarizer.serving import deploy


class FakeCloudFormation:
    def __init__(self, exists=False, in_progress_first=False):
        self.exists = exists
        self.created = None
        self.deleted = False
        self._in_progress_pending = in_progress_first

    def _missing(self):
        return ClientError({"Error": {"Code": "ValidationError",
                                      "Message": f"Stack with id {deploy.UI_STACK_NAME} does not exist"}},
                           "DescribeStacks")

    def describe_stacks(self, StackName):
        if not self.exists:
            raise self._missing()
        return {"Stacks": [{"StackStatus": "CREATE_COMPLETE",
                            "Outputs": [{"OutputKey": "Endpoint",
                                         "OutputValue": "https://ng-abc123.ecs.us-east-1.on.aws"}]}]}

    def create_stack(self, **kwargs):
        self.created = kwargs
        self.exists = True

    def delete_stack(self, StackName):
        if not self.exists:
            raise self._missing()
        self.deleted = True
        self.exists = False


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


class FakeIam:
    def __init__(self, exists=True):
        self.exists = exists
        self.deleted = []

    def get_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "GetRole")
        return {"Role": {"Arn": f"arn:aws:iam::{deploy.ACCOUNT_ID}:role/{RoleName}"}}

    def delete_role_policy(self, RoleName, PolicyName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRolePolicy")

    def delete_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRole")
        self.deleted.append(RoleName)


def test_deploy_ui_creates_repo_and_stack():
    cf, ecr = FakeCloudFormation(exists=False), FakeEcr(exists=True)
    url = deploy.deploy_ui(cf, ecr)
    assert cf.created["StackName"] == deploy.UI_STACK_NAME
    assert "CAPABILITY_NAMED_IAM" in cf.created["Capabilities"]
    template = json.loads(cf.created["TemplateBody"])
    service = template["Resources"]["ExpressService"]
    props = service["Properties"]
    assert service["Type"] == "AWS::ECS::ExpressGatewayService"
    container = props["PrimaryContainer"]
    assert container["Image"] == deploy.UI_IMAGE_URI
    assert container["ContainerPort"] == 8501
    env = {e["Name"]: e["Value"] for e in container["Environment"]}
    assert env["SAGEMAKER_ENDPOINT_NAME"] == deploy.ENDPOINT_NAME
    assert props["HealthCheckPath"] == "/"
    # task role lets the container invoke exactly our endpoint
    task_role = template["Resources"]["TaskRole"]
    stmt = task_role["Properties"]["Policies"][0]["PolicyDocument"]["Statement"][0]
    assert stmt["Resource"] == deploy.ENDPOINT_ARN
    assert "sagemaker:InvokeEndpoint" in stmt["Action"]
    assert url.startswith("https://")


def test_deploy_ui_idempotent_when_stack_exists():
    cf = FakeCloudFormation(exists=True)
    url = deploy.deploy_ui(cf, FakeEcr(exists=True))
    assert cf.created is None
    assert url.startswith("https://")


def test_deploy_ui_waits_for_in_progress_stack():
    cf = FakeCloudFormation(exists=True, in_progress_first=True)
    url = deploy.deploy_ui(cf, FakeEcr(exists=True))
    assert cf.created is None
    assert not cf.deleted
    assert url.startswith("https://")


def test_task_execution_role_uses_managed_policy():
    template = deploy._ui_template()
    exec_role = template["Resources"]["TaskExecutionRole"]
    assert "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy" in \
        exec_role["Properties"]["ManagedPolicyArns"]
    infra_role = template["Resources"]["InfrastructureRole"]
    assert "arn:aws:iam::aws:policy/service-role/AmazonECSInfrastructureRoleforExpressGatewayServices" in \
        infra_role["Properties"]["ManagedPolicyArns"]


def test_destroy_all_now_includes_ui():
    sm = _FakeSageMaker(endpoint_exists=True)
    iam = FakeIam(exists=True)
    cf, ecr = FakeCloudFormation(exists=True), FakeEcr(exists=True)
    deleted = deploy.destroy_all(sm, iam, cloudformation=cf, ecr=ecr)
    assert cf.deleted
    assert ecr.deleted_repo
    assert any("uds-summarizer-ui" in d for d in deleted)


class _FakeSageMaker:
    def __init__(self, endpoint_exists=True):
        self.endpoint_exists = endpoint_exists
        self.config_exists = True
        self.model_exists = True

    def _validation(self, op):
        return ClientError({"Error": {"Code": "ValidationException", "Message": "not found"}}, op)

    def delete_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise self._validation("DeleteEndpoint")
        self.endpoint_exists = False

    def delete_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise self._validation("DeleteEndpointConfig")
        self.config_exists = False

    def delete_model(self, ModelName):
        if not self.model_exists:
            raise self._validation("DeleteModel")
        self.model_exists = False
