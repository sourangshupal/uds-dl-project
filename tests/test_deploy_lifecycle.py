import io
import json
import tarfile

from botocore.exceptions import ClientError

from summarizer.serving import deploy


class FakeIam:
    def __init__(self, exists=True):
        self.exists = exists
        self.created = False

    def get_role(self, RoleName):
        if not self.exists:
            raise ClientError({"Error": {"Code": "NoSuchEntity", "Message": "nope"}}, "GetRole")
        return {"Role": {"Arn": deploy.ROLE_ARN}}

    def create_role(self, RoleName, AssumeRolePolicyDocument):
        self.created = True

    def put_role_policy(self, RoleName, PolicyName, PolicyDocument):
        pass


class FakeS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = Body.read() if hasattr(Body, "read") else Body


class FakeSageMaker:
    def __init__(self, endpoint_exists=False, config_exists=True, status="InService",
                 model_exists=False):
        self.endpoint_exists = endpoint_exists
        self.config_exists = config_exists
        self.model_exists = model_exists
        self.status = status
        self.created_model = None
        self.created_config = None
        self.created_endpoint = None
        self.deleted_endpoint = False
        self.deleted_config = False
        self.deleted_model = False

    def _validation(self, op, msg):
        return ClientError({"Error": {"Code": "ValidationException", "Message": msg}}, op)

    def describe_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise self._validation("DescribeEndpoint", f"Could not find endpoint {EndpointName}")
        return {"EndpointName": EndpointName, "EndpointStatus": self.status,
                "EndpointConfigName": deploy.ENDPOINT_CONFIG_NAME}

    def create_model(self, **kwargs):
        if self.model_exists:
            raise self._validation("CreateModel",
                                   f'Cannot create already existing model "{deploy.MODEL_NAME}"')
        self.created_model = kwargs
        self.model_exists = True

    def create_endpoint_config(self, **kwargs):
        if self.config_exists:
            raise self._validation("CreateEndpointConfig",
                                   f'Cannot create already existing endpoint configuration '
                                   f'"{deploy.ENDPOINT_CONFIG_NAME}"')
        self.created_config = kwargs
        self.config_exists = True

    def create_endpoint(self, **kwargs):
        self.created_endpoint = kwargs
        self.endpoint_exists = True
        self.status = "InService"

    def delete_endpoint(self, EndpointName):
        if not self.endpoint_exists:
            raise self._validation("DeleteEndpoint", "not found")
        self.deleted_endpoint = True
        self.endpoint_exists = False

    def delete_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise self._validation("DeleteEndpointConfig", "not found")
        self.deleted_config = True
        self.config_exists = False

    def delete_model(self, ModelName):
        self.deleted_model = True

    def describe_endpoint_config(self, EndpointConfigName):
        if not self.config_exists:
            raise self._validation("DescribeEndpointConfig", "not found")
        return {"ProductionVariants": [{"InstanceType": deploy.INSTANCE_TYPE,
                                        "ModelName": deploy.MODEL_NAME}]}

    def describe_model(self, ModelName):
        if not self.model_exists:
            raise self._validation("DescribeModel", "not found")
        return {"PrimaryContainer": {"ModelDataUrl": deploy.MODEL_S3_URI}}


def test_start_creates_full_stack_when_nothing_exists():
    sm, iam, s3 = FakeSageMaker(config_exists=False), FakeIam(), FakeS3()
    assert deploy.start(sm, iam, s3, wait=False) == "creating"
    container = sm.created_model["PrimaryContainer"]
    assert container["Image"] == deploy.DLC_IMAGE
    assert container["ModelDataUrl"] == deploy.MODEL_S3_URI
    assert container["Environment"]["SAGEMAKER_PROGRAM"] == "inference.py"
    variant = sm.created_config["ProductionVariants"][0]
    assert variant["InstanceType"] == "ml.g4dn.xlarge"
    assert variant["InitialInstanceCount"] == 1
    assert sm.created_config["EndpointConfigName"] == deploy.ENDPOINT_CONFIG_NAME
    assert sm.created_endpoint["EndpointConfigName"] == deploy.ENDPOINT_CONFIG_NAME
    # sourcedir tarball uploaded, containing the two flat files the container imports
    bucket, key = deploy._split_s3_uri(deploy.SAGEMAKER_SOURCE_S3_URI)
    buf = io.BytesIO(s3.objects[(bucket, key)])
    names = tarfile.open(fileobj=buf, mode="r:gz").getnames()
    assert "inference.py" in names
    assert "predictor.py" in names


def test_start_wait_returns_in_service():
    sm, iam, s3 = FakeSageMaker(), FakeIam(), FakeS3()
    assert deploy.start(sm, iam, s3, wait=True) == "in-service"


def test_start_is_noop_when_endpoint_exists():
    sm, iam = FakeSageMaker(endpoint_exists=True), FakeIam()
    assert deploy.start(sm, iam, wait=False) == "exists"
    assert sm.created_endpoint is None


def test_stop_deletes_only_endpoint():
    sm = FakeSageMaker(endpoint_exists=True)
    assert deploy.stop(sm) == "deleted"
    assert sm.deleted_endpoint
    assert not sm.deleted_model


def test_stop_absent_is_noop():
    sm = FakeSageMaker(endpoint_exists=False)
    assert deploy.stop(sm) == "absent"


def test_status_reports_state_and_model():
    sm = FakeSageMaker(endpoint_exists=True, model_exists=True)
    info = deploy.status(sm)
    assert info["endpoint"] == "InService"
    assert info["model_s3_uri"] == deploy.MODEL_S3_URI
    assert info["instance_type"] == "ml.g4dn.xlarge"


def test_status_when_nothing_exists():
    sm = FakeSageMaker(endpoint_exists=False, config_exists=False, model_exists=False)
    info = deploy.status(sm)
    assert info["endpoint"] is None


def test_start_recreates_failed_endpoint():
    sm = FakeSageMaker(endpoint_exists=True, status="Failed")
    iam, s3 = FakeIam(), FakeS3()
    assert deploy.start(sm, iam, s3, wait=False) == "creating"
    assert sm.deleted_endpoint
    assert sm.created_endpoint is not None


def test_start_swallows_already_exists_races():
    sm = FakeSageMaker(model_exists=True, config_exists=True)
    iam, s3 = FakeIam(), FakeS3()
    assert deploy.start(sm, iam, s3, wait=False) == "creating"
    assert sm.created_endpoint is not None
