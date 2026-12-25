import json

from botocore.exceptions import ClientError

from summarizer.serving import deploy


class FakeIam:
    """Hand-rolled IAM client fake; raises real ClientError shapes."""

    def __init__(self, exists=False):
        self.exists = exists
        self.created = False
        self.deleted = False
        self.assume_role_policy = None
        self.policy_document = None
        self.policy_deleted = False

    def _no_such_entity(self, op):
        return ClientError(
            {"Error": {"Code": "NoSuchEntity", "Message": f"{op} not found"}},
            op,
        )

    def get_role(self, RoleName):
        if not self.exists:
            raise self._no_such_entity("GetRole")
        return {"Role": {"Arn": deploy.ROLE_ARN}}

    def create_role(self, RoleName, AssumeRolePolicyDocument):
        self.created = True
        self.assume_role_policy = json.loads(AssumeRolePolicyDocument)

    def put_role_policy(self, RoleName, PolicyName, PolicyDocument):
        self.policy_document = json.loads(PolicyDocument)

    def delete_role_policy(self, RoleName, PolicyName):
        if not self.exists:
            raise self._no_such_entity("DeleteRolePolicy")
        self.policy_deleted = True

    def delete_role(self, RoleName):
        if not self.exists:
            raise self._no_such_entity("DeleteRole")
        self.deleted = True


def test_ensure_role_creates_when_missing():
    iam = FakeIam()
    arn = deploy.ensure_role(iam)
    assert arn == deploy.ROLE_ARN
    assert iam.created
    assert iam.assume_role_policy["Statement"][0]["Principal"]["Service"] == "sagemaker.amazonaws.com"
    s3 = next(s for s in iam.policy_document["Statement"]
              if s["Action"] == "s3:GetObject")
    s3_resources = s3["Resource"] if isinstance(s3["Resource"], list) else [s3["Resource"]]
    assert deploy.MODEL_S3_ARN in s3_resources


def test_ecr_token_scoped_to_account_and_pulls_to_repo():
    iam = FakeIam()
    deploy.ensure_role(iam)
    token = next(s for s in iam.policy_document["Statement"]
                 if s["Action"] == "ecr:GetAuthorizationToken")
    assert token["Resource"] == "*"
    pulls = next(s for s in iam.policy_document["Statement"]
                 if "ecr:BatchGetImage" in s["Action"])
    assert "ecr:GetAuthorizationToken" not in pulls["Action"]
    assert pulls["Resource"] == \
        "arn:aws:ecr:us-east-1:763104351884:repository/pytorch-inference"


def test_sourcedir_tarball_is_readable():
    iam = FakeIam()
    deploy.ensure_role(iam)
    get_objects = [s for s in iam.policy_document["Statement"]
                   if s["Action"] == "s3:GetObject"]
    resources = [r for s in get_objects for r in
                 (s["Resource"] if isinstance(s["Resource"], list) else [s["Resource"]])]
    assert deploy.MODEL_S3_ARN in resources
    assert deploy.SOURCE_S3_ARN in resources


def test_ensure_role_idempotent():
    iam = FakeIam(exists=True)
    assert deploy.ensure_role(iam) == deploy.ROLE_ARN
    assert not iam.created


def test_delete_role_absent_is_noop():
    iam = FakeIam(exists=False)
    deploy.delete_role(iam)  # must not raise
    assert not iam.deleted


def test_delete_role_deletes_when_present():
    iam = FakeIam(exists=True)
    deploy.delete_role(iam)
    assert iam.policy_deleted
    assert iam.deleted
