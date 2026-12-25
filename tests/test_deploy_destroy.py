from botocore.exceptions import ClientError

from summarizer.serving import deploy


class FakeIam:
    def __init__(self, exists=False):
        self.exists = exists
        self.deleted = False

    def get_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "GetRole")
        return {"Role": {"Arn": deploy.ROLE_ARN}}

    def delete_role_policy(self, RoleName, PolicyName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRolePolicy")

    def detach_role_policy(self, RoleName, PolicyArn):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DetachRolePolicy")

    def delete_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "DeleteRole")
        self.deleted = True


class FakeSageMaker:
    def __init__(self, endpoint_exists=False, config_exists=True, model_exists=True):
        self.endpoint_exists = endpoint_exists
        self.config_exists = config_exists
        self.model_exists = model_exists
        self.deleted_endpoint = False
        self.deleted_config = False
        self.deleted_model = False

    def _validation(self, op):
        return ClientError({"Error": {"Code": "ValidationException", "Message": "not found"}}, op)

    def delete_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise self._validation("DeleteEndpoint")
        self.deleted_endpoint = True
        self.endpoint_exists = False

    def delete_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise self._validation("DeleteEndpointConfig")
        self.deleted_config = True
        self.config_exists = False

    def delete_model(self, ModelName):
        if not self.model_exists:
            raise self._validation("DeleteModel")
        self.deleted_model = True
        self.model_exists = False


def test_destroy_all_with_nothing_present_completes():
    sm = FakeSageMaker(endpoint_exists=False, config_exists=False, model_exists=False)
    iam = FakeIam(exists=False)
    assert deploy.destroy_all(sm, iam) == []


def test_destroy_all_deletes_everything():
    sm, iam = FakeSageMaker(endpoint_exists=True), FakeIam(exists=True)
    deleted = deploy.destroy_all(sm, iam)
    assert sm.deleted_endpoint
    assert sm.deleted_config
    assert sm.deleted_model
    assert iam.deleted
    assert deploy.ENDPOINT_NAME in deleted


def test_destroy_all_survives_partial_state():
    sm = FakeSageMaker(endpoint_exists=True, config_exists=False)
    iam = FakeIam(exists=True)
    deploy.destroy_all(sm, iam)  # must not raise
    assert sm.deleted_endpoint
    assert sm.deleted_model
    assert iam.deleted
