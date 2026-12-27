import importlib
import os
from pathlib import Path

import yaml


class _CfnLoader(yaml.SafeLoader):
    """SafeLoader that tolerates CloudFormation intrinsic tags (!Ref, !Sub, ...)."""


def _cfn_unknown(loader, tag_suffix, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_scalar(node)


_CfnLoader.add_multi_constructor("!", _cfn_unknown)


def _load_cfn(path):
    return yaml.load(path.read_text(), Loader=_CfnLoader)

from summarizer.serving import deploy

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_VARS = (
    "SAGEMAKER_REGION", "AWS_ACCOUNT_ID", "SAGEMAKER_ENDPOINT_NAME",
    "SAGEMAKER_MODEL_NAME", "SAGEMAKER_ENDPOINT_CONFIG_NAME",
    "SAGEMAKER_ROLE_NAME", "SAGEMAKER_ROLE_ARN", "SAGEMAKER_INSTANCE_TYPE",
    "SAGEMAKER_SERVING_BUCKET", "SERVING_MODEL_S3_KEY", "SERVING_MODEL_S3_URI",
    "SERVING_MODEL_S3_ARN", "SAGEMAKER_DLC_IMAGE", "SAGEMAKER_DLC_REPO_ARN",
    "SAGEMAKER_UI_SERVICE_NAME", "SAGEMAKER_UI_ECR_REPOSITORY",
)


def _reload_clean():
    for name in ENV_VARS:
        os.environ.pop(name, None)
    return importlib.reload(deploy)


def test_defaults_match_live_stack():
    assert deploy.REGION == "us-east-1"
    assert deploy.ENDPOINT_NAME == "uds-summarizer-endpoint"
    assert deploy.INSTANCE_TYPE == "ml.g4dn.xlarge"
    assert deploy.MODEL_S3_URI == (
        f"s3://sagemaker-{deploy.REGION}-{deploy.ACCOUNT_ID}"
        "/uds-summarizer/serving/model-with-code.tar.gz"
    )
    assert deploy.UI_SERVICE_NAME == "uds-summarizer-ui"


def test_env_overrides_remap_constants(monkeypatch):
    monkeypatch.setenv("AWS_ACCOUNT_ID", "123456789012")
    monkeypatch.setenv("SAGEMAKER_REGION", "eu-west-1")
    monkeypatch.setenv("SAGEMAKER_ENDPOINT_NAME", "student-endpoint")
    monkeypatch.setenv("SAGEMAKER_SERVING_BUCKET", "student-serving-bucket")
    try:
        reloaded = importlib.reload(deploy)
        assert reloaded.ACCOUNT_ID == "123456789012"
        assert reloaded.REGION == "eu-west-1"
        assert reloaded.ENDPOINT_NAME == "student-endpoint"
        assert reloaded.MODEL_S3_URI == (
            "s3://student-serving-bucket/uds-summarizer/serving/model-with-code.tar.gz"
        )
        assert reloaded.MODEL_S3_ARN == (
            "arn:aws:s3:::student-serving-bucket/uds-summarizer/serving/model-with-code.tar.gz"
        )
        assert reloaded.ENDPOINT_ARN == (
            "arn:aws:sagemaker:eu-west-1:123456789012:endpoint/student-endpoint"
        )
        assert reloaded.image_uri("v1") == (
            "123456789012.dkr.ecr.eu-west-1.amazonaws.com/uds-summarizer-ui:v1"
        )
    finally:
        _reload_clean()


def test_empty_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("AWS_ACCOUNT_ID", "")
    try:
        reloaded = importlib.reload(deploy)
        assert reloaded.ACCOUNT_ID == "685057748560"
    finally:
        _reload_clean()


def test_inference_cloudformation_template():
    template = _load_cfn(REPO_ROOT / "infra" / "aws-inference.yaml")
    assert template["Resources"]["GitHubRole"]["Type"] == "AWS::IAM::Role"
    statement = (template["Resources"]["GitHubRole"]
                 ["Properties"]["AssumeRolePolicyDocument"]["Statement"][0])
    condition = statement["Condition"]["StringEquals"]
    subject = condition["token.actions.githubusercontent.com:sub"]
    assert subject == "repo:${GitHubRepository}:ref:refs/heads/${GitHubBranch}"
    # The role may create the OIDC provider itself, or reuse an existing one.
    assert "GitHubOidc" in template["Resources"]
    assert "CreateOIDCProvider" in template["Conditions"]
    outputs = template["Outputs"]
    assert "GitHubRoleArn" in outputs
    # SageMaker evaluates CreateEndpoint against the endpoint-config ARN too —
    # the role must allow it on both resource types or CI endpoint creation fails.
    create_statements = [
        s for s in (template["Resources"]["GitHubRole"]["Properties"]["Policies"][0]
                    ["PolicyDocument"]["Statement"])
        if "sagemaker:CreateEndpoint" in (s.get("Action") or [])
    ]
    resources = [r for s in create_statements for r in (s["Resource"]
                if isinstance(s["Resource"], list) else [s["Resource"]])]
    assert any(":endpoint/" in r for r in resources)
    assert any(":endpoint-config/" in r for r in resources)
    # UpdateExpressGatewayService registers a new task definition revision.
    actions = [a for s in (template["Resources"]["GitHubRole"]["Properties"]
                           ["Policies"][0]["PolicyDocument"]["Statement"])
               for a in (s.get("Action") or [])]
    assert "ecs:RegisterTaskDefinition" in actions


def test_workflows_call_cli_and_gate_destruction():
    workflows = REPO_ROOT / ".github" / "workflows"
    start = (workflows / "inference-endpoint-start.yml").read_text()
    assert "uv run summarizer-endpoint start" in start
    assert "summarizer-endpoint invoke" in start
    assert "INFERENCE_ROLE_ARN" in start
    stop = (workflows / "inference-endpoint-stop.yml").read_text()
    assert "summarizer-endpoint stop" in stop
    ui = (workflows / "inference-deploy-ui.yml").read_text()
    assert "--platform linux/amd64" in ui
    assert "deploy-ui --image-tag" in ui
    destroy = (workflows / "inference-destroy-all.yml").read_text()
    assert "destroy-all" in destroy
    # Destruction must require an explicit typed confirmation.
    assert "inputs.confirm == 'DESTROY'" in destroy
    # The nightly stop cron ships disabled until the demo week is over.
    assert "#   - cron:" in stop
