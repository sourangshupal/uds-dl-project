import pytest
from botocore.exceptions import ClientError

from summarizer.serving import deploy


class FakeIam:
    def __init__(self, exists=False):
        self.exists = exists
        self.created = []
        self.policy_document = None
        self.assume_role_policy = None
        self.deleted = []

    def get_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "GetRole")
        return {"Role": {"Arn": f"arn:aws:iam::{deploy.ACCOUNT_ID}:role/{RoleName}"}}

    def create_role(self, RoleName, AssumeRolePolicyDocument):
        self.created.append(RoleName)
        self.assume_role_policy = __import__("json").loads(AssumeRolePolicyDocument)

    def put_role_policy(self, RoleName, PolicyName, PolicyDocument):
        self.policy_document = __import__("json").loads(PolicyDocument)

    def delete_role_policy(self, RoleName, PolicyName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRolePolicy")

    def delete_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRole")
        self.deleted.append(RoleName)


class FakeEcr:
    def __init__(self, exists=False):
        self.exists = exists
        self.created_repo = None
        self.deleted_repo = None

    def create_repository(self, RepositoryName):
        if self.exists:
            raise ClientError({"Error": {"Code": "RepositoryAlreadyExistsException",
                                         "Message": "exists"}}, "CreateRepository")
        self.created_repo = RepositoryName
        self.exists = True

    def delete_repository(self, RepositoryName, Force=False):
        if not self.exists:
            raise ClientError({"Error": {"Code": "RepositoryNotFoundException",
                                         "Message": "nope"}}, "DeleteRepository")
        self.deleted_repo = RepositoryName
        self.exists = False


class FakeAppRunner:
    def __init__(self, service_exists=False):
        self.service_exists = service_exists
        self.created_service = None
        self.deleted_service = False

    def _arn(self):
        return f"arn:aws:apprunner:us-east-1:{deploy.ACCOUNT_ID}:service/{deploy.UI_SERVICE_NAME}/abc123"

    def _not_found(self):
        return ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": "nope"}},
                           "DeleteService")

    def list_services(self):
        services = []
        if self.service_exists:
            services.append({"ServiceName": deploy.UI_SERVICE_NAME,
                             "ServiceArn": self._arn(), "Status": "RUNNING"})
        return {"ServiceSummaryList": services}

    def describe_service(self, ServiceArn):
        if not self.service_exists:
            raise self._not_found()
        return {"Service": {"ServiceArn": ServiceArn, "Status": "RUNNING",
                            "ServiceUrl": "https://uds-summarizer-ui.example.awsapprunner.com"}}

    def create_service(self, **kwargs):
        self.created_service = kwargs
        self.service_exists = True
        return {"Service": {"ServiceArn": self._arn(), "Status": "OPERATION_IN_PROGRESS"}}

    def delete_service(self, ServiceArn):
        if not self.service_exists:
            raise self._not_found()
        self.deleted_service = True
        self.service_exists = False


def test_deploy_ui_creates_repo_and_service():
    ecr, apprunner, iam = FakeEcr(), FakeAppRunner(), FakeIam()
    url = deploy.deploy_ui(ecr, apprunner, iam)
    assert ecr.created_repo == "uds-summarizer-ui"
    svc = apprunner.created_service
    assert svc["ServiceName"] == "uds-summarizer-ui"
    image_cfg = svc["SourceConfiguration"]["ImageRepository"]["ImageConfiguration"]
    env = {e["Name"]: e["Value"] for e in image_cfg["RuntimeEnvironmentVariables"]}
    assert env["SAGEMAKER_ENDPOINT_NAME"] == deploy.ENDPOINT_NAME
    assert svc["InstanceConfiguration"]["InstanceRoleArn"].endswith("uds-summarizer-ui-instance")
    assert url.startswith("https://")


def test_deploy_ui_idempotent_when_service_exists():
    apprunner = FakeAppRunner(service_exists=True)
    url = deploy.deploy_ui(FakeEcr(exists=True), apprunner, FakeIam())
    assert apprunner.created_service is None
    assert url.startswith("https://")


def test_instance_role_policy_scoped_to_invoke():
    iam = FakeIam()
    deploy.ensure_ui_instance_role(iam)
    stmt = next(s for s in iam.policy_document["Statement"]
                if "sagemaker:InvokeEndpoint" in s["Action"])
    assert stmt["Resource"] == \
        "arn:aws:sagemaker:us-east-1:685057748560:endpoint/uds-summarizer-endpoint"


def test_destroy_all_now_includes_ui():
    sm = _FakeSageMaker(endpoint_exists=True)
    iam = FakeIam(exists=True)
    apprunner, ecr = FakeAppRunner(service_exists=True), FakeEcr(exists=True)
    deleted = deploy.destroy_all(sm, iam, apprunner=apprunner, ecr=ecr)
    assert apprunner.deleted_service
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
