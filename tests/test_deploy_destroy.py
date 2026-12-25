import pytest
from botocore.exceptions import ClientError

from summarizer.serving import deploy


def _validation(op, msg="not found"):
    return ClientError({"Error": {"Code": "ValidationException", "Message": msg}}, op)


def _in_use(op):
    return ClientError({"Error": {"Code": "ValidationException",
                                  "Message": "Resource is in use by endpoint"}}, op)


class FakeSageMaker:
    """Async-faithful fake: deletion transitions through visible states."""

    def __init__(self, endpoint_exists=False, config_exists=True, model_exists=True,
                 config_in_use_times=0, model_in_use_times=0):
        self.endpoint_exists = endpoint_exists
        self.endpoint_status = "InService" if endpoint_exists else None
        self.config_exists = config_exists
        self.model_exists = model_exists
        self.config_in_use = config_in_use_times
        self.model_in_use = model_in_use_times
        self.deleted_endpoint = False
        self.deleted_config = False
        self.deleted_model = False
        self._endpoint_delete_polls = 0

    def describe_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise _validation("DescribeEndpoint", "Could not find endpoint")
        if self.endpoint_status == "Deleting":
            self._endpoint_delete_polls += 1
            if self._endpoint_delete_polls >= 2:
                self.endpoint_exists = False
                raise _validation("DescribeEndpoint", "Could not find endpoint")
        return {"EndpointStatus": self.endpoint_status}

    def delete_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise _validation("DeleteEndpoint", "Could not find endpoint")
        self.deleted_endpoint = True
        self.endpoint_status = "Deleting"

    def describe_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise _validation("DescribeEndpointConfig", "Could not find endpoint configuration")
        return {"EndpointConfigName": EndpointConfigName}

    def delete_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise _validation("DeleteEndpointConfig", "Could not find endpoint configuration")
        if self.config_in_use > 0:
            self.config_in_use -= 1
            raise _in_use("DeleteEndpointConfig")
        self.config_exists = False
        self.deleted_config = True

    def describe_model(self, ModelName):
        if not self.model_exists:
            raise _validation("DescribeModel", "Could not find model")
        return {"PrimaryContainer": {"ModelDataUrl": deploy.MODEL_S3_URI,
                                     "Image": deploy.DLC_IMAGE}}

    def delete_model(self, ModelName):
        if not self.model_exists:
            raise _validation("DeleteModel", "Could not find model")
        if self.model_in_use > 0:
            self.model_in_use -= 1
            raise _in_use("DeleteModel")
        self.model_exists = False
        self.deleted_model = True


class FakeIam:
    def __init__(self, exists=True, conflict_times=0):
        self.exists = exists
        self.conflict_times = conflict_times
        self.deleted = []

    def get_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "GetRole")
        return {"Role": {"Arn": f"arn:aws:iam::{deploy.ACCOUNT_ID}:role/{RoleName}"}}

    def delete_role_policy(self, RoleName, PolicyName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRolePolicy")

    def detach_role_policy(self, RoleName, PolicyArn):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DetachRolePolicy")

    def delete_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRole")
        if self.conflict_times > 0:
            self.conflict_times -= 1
            raise ClientError({"Error": {"Code": "DeleteConflict",
                                         "Message": "role has dependent resources"}}, "DeleteRole")
        self.deleted.append(RoleName)


class FakeEcs:
    """Gateway remains describable while draining, then disappears."""

    def __init__(self, exists=False, gone_after=2):
        self.gone = not exists
        self.draining = False
        self.gone_after = gone_after
        self._polls = 0
        self.deleted = False

    def describe_express_gateway_service(self, serviceArn, include=None):
        if self.gone:
            raise ClientError({"Error": {"Code": "ResourceNotFoundException",
                                         "Message": "nope"}}, "DescribeExpressGatewayService")
        if self.draining:
            self._polls += 1
            if self._polls >= self.gone_after:
                self.gone = True
                raise ClientError({"Error": {"Code": "ResourceNotFoundException",
                                             "Message": "nope"}},
                                  "DescribeExpressGatewayService")
        return {"service": {"serviceArn": serviceArn, "activeConfigurations": []}}

    def delete_express_gateway_service(self, serviceArn):
        self.deleted = True
        self.draining = True
        return {"service": {"serviceArn": serviceArn}}


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch):
    monkeypatch.setattr(deploy, "_RETRY_SLEEP_SECONDS", 0.001)


def test_destroy_all_with_nothing_present_completes():
    sm = FakeSageMaker(endpoint_exists=False, config_exists=False, model_exists=False)
    assert deploy.destroy_all(sm, FakeIam(exists=False), ecs=FakeEcs(exists=False)) == []


def test_destroy_all_deletes_everything():
    sm = FakeSageMaker(endpoint_exists=True)
    iam = FakeIam(exists=True)
    ecs = FakeEcs(exists=True)
    deleted = deploy.destroy_all(sm, iam, ecs=ecs)
    assert sm.deleted_endpoint and sm.deleted_config and sm.deleted_model
    assert ecs.deleted
    assert iam.deleted
    assert deploy.ENDPOINT_NAME in deleted


def test_destroy_all_survives_partial_state():
    sm = FakeSageMaker(endpoint_exists=True, config_exists=False, model_exists=True)
    iam = FakeIam(exists=True)
    deploy.destroy_all(sm, iam, ecs=FakeEcs(exists=False))  # must not raise
    assert sm.deleted_endpoint and sm.deleted_model


def test_destroy_waits_for_async_deletions_and_retries_conflicts():
    sm = FakeSageMaker(endpoint_exists=True, config_in_use_times=1, model_in_use_times=1)
    iam = FakeIam(exists=True, conflict_times=1)
    ecs = FakeEcs(exists=True, gone_after=3)
    deleted = deploy.destroy_all(sm, iam, ecs=ecs)
    assert sm.deleted_config and sm.deleted_model and ecs.deleted
    assert deploy.ENDPOINT_NAME in deleted


def test_destroy_surfaces_unexpected_validation_errors():
    class Broken(FakeSageMaker):
        def delete_endpoint_config(self, EndpointConfigName):
            raise _validation("DeleteEndpointConfig", "some unrelated failure")

    sm = Broken(endpoint_exists=True)
    with pytest.raises(ClientError, match="some unrelated failure"):
        deploy.destroy_all(sm, FakeIam(), ecs=None)


class FakeIamWithPolicyTracking:
    def __init__(self):
        self.exists = set()
        self.put_calls = 0
        self.attach_calls = 0

    def get_role(self, RoleName):
        if RoleName not in self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "GetRole")
        return {"Role": {"Arn": f"arn:aws:iam::{deploy.ACCOUNT_ID}:role/{RoleName}"}}

    def create_role(self, RoleName, AssumeRolePolicyDocument):
        self.exists.add(RoleName)

    def put_role_policy(self, RoleName, PolicyName, PolicyDocument):
        self.put_calls += 1

    def attach_role_policy(self, RoleName, PolicyArn):
        self.attach_calls += 1


def test_ui_roles_upsert_policies_on_existing_role():
    iam = FakeIamWithPolicyTracking()
    deploy.ensure_ui_task_role(iam)
    assert iam.put_calls == 1
    deploy.ensure_ui_task_role(iam)  # role now exists but policy must still be upserted
    assert iam.put_calls == 2
    deploy.ensure_ui_execution_role(iam)
    deploy.ensure_ui_execution_role(iam)
    assert iam.attach_calls == 2
