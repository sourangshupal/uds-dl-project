# SageMaker inference endpoint + Streamlit UI — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy the fine-tuned FLAN-T5-base summarizer as an on-demand SageMaker real-time endpoint with a Streamlit demo UI on App Runner, costing ~$0 between demo sessions.

**Architecture:** A PyTorch inference DLC hosts a small `inference.py` reusing the existing `Summarizer` chunking class. A `summarizer-endpoint` CLI manages IAM role, model, endpoint config, endpoint (start/stop/invoke/status/destroy-all), plus an App Runner `deploy-ui` subcommand. The Streamlit UI invokes the endpoint via boto3.

**Tech Stack:** Python 3.12, boto3, Streamlit, AWS SageMaker (real-time inference), App Runner, ECR, pytest with mocked boto3.

**Spec:** `docs/superpowers/specs/2026-12-25-sagemaker-inference-deployment-design.md`

## Global Constraints

- Region: `us-east-1`; AWS account `685057748560` (from `aws sts get-caller-identity`).
- Model S3 URI (swap point if user picks another run): `s3://sagemaker-us-east-1-685057748560/uds-summarizer/jobs/uds-50587752661-1/output/uds-50587752661-1/output/model.tar.gz`
- Instance type: `ml.g4dn.xlarge`, instance count 1, on-demand.
- Endpoint name: `uds-summarizer-endpoint`. IAM role name: `uds-summarizer-sagemaker-execution`. App Runner service name: `uds-summarizer-ui`. ECR repo: `uds-summarizer-ui`. App Runner instance role: `uds-summarizer-ui-instance`.
- Input limit: 100,000 chars (mirrors `SummarizeRequest`); response JSON keys: `summary`, `input_tokens`, `chunk_count`, `generation_seconds`.
- Never print or store credentials; no secrets in the repo.
- All CLI operations idempotent; `stop` deletes only the Endpoint; `destroy-all` never touches S3 training artifacts.
- Tests run offline: boto3 must be mocked/stubbed in unit tests (no AWS calls in `pytest`).

## Review Focus

1. Invoke when endpoint is stopped/deleted → friendly "run `uv run summarizer-endpoint start`" message, not a stack trace (pinned in Task 4 + Task 6 tests).
2. Input over 100,000 chars → clear validation error surfaced by `input_fn` and the UI (Task 1 + Task 6 tests).
3. `model.tar.gz` with nested model dir → `model_fn` finds it one level down (Task 1 test).
4. `start` re-run while endpoint exists → no-op, no duplicate resources (Task 3 test).
5. `destroy-all` with some resources already gone → completes without error (Task 5 test).
6. UI without `SAGEMAKER_ENDPOINT_NAME` set → clear configuration error, not a crash (Task 6 test).

---

### Task 1: SageMaker inference module

**Files:**
- Create: `src/summarizer/serving/__init__.py` (empty)
- Create: `src/summarizer/serving/inference.py`
- Test: `tests/test_serving_inference.py`

**Interfaces:**
- Consumes: `summarizer.inference.predictor.Summarizer` (constructor `Summarizer(model_path: str)`; method `summarize(text: str) -> dict` with keys `summary`, `input_tokens`, `chunk_count`, `generation_seconds`; raises `InvalidInput` on empty/oversized input).
- Produces (SageMaker DLC contract, called by the container, not our code):
  - `model_fn(model_dir: str) -> Summarizer`
  - `input_fn(body: bytes, content_type: str) -> str`
  - `predict_fn(text: str, model: Summarizer) -> dict`
  - `output_fn(prediction: dict, accept: str) -> tuple[str, str]`
  - Later tasks rely on `MAX_TEXT_CHARS = 100_000` in this module.

- [ ] **Step 1: Write the failing test**

```python
def test_input_fn_accepts_valid_json():
    body = json.dumps({"text": "hello"}).encode()
    assert inference.input_fn(body, "application/json") == "hello"

def test_input_fn_rejects_oversized_text():
    body = json.dumps({"text": "a" * 100_001}).encode()
    with pytest.raises(ValueError, match="100,000"):
        inference.input_fn(body, "application/json")

def test_input_fn_rejects_bad_content_type():
    with pytest.raises(ValueError, match="application/json"):
        inference.input_fn(b"x", "text/plain")

def test_model_fn_uses_model_dir_when_config_present(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    fake = object()
    monkeypatch.setattr(inference, "Summarizer", lambda path: fake)
    assert inference.model_fn(str(tmp_path)) is fake

def test_model_fn_falls_back_one_level_down(tmp_path, monkeypatch):
    nested = tmp_path / "checkpoint-125"
    nested.mkdir()
    (nested / "config.json").write_text("{}")
    fake = object()
    seen = []
    monkeypatch.setattr(inference, "Summarizer", lambda path: seen.append(path) or fake)
    assert inference.model_fn(str(tmp_path)) is fake
    assert seen == [str(nested)]

def test_model_fn_raises_when_no_config(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "Summarizer", lambda path: object())
    with pytest.raises(FileNotFoundError):
        inference.model_fn(str(tmp_path))

def test_output_fn_serializes_prediction():
    body, ctype = inference.output_fn({"summary": "s", "input_tokens": 1,
                                       "chunk_count": 1, "generation_seconds": 0.1},
                                      "application/json")
    assert ctype == "application/json"
    assert json.loads(body)["summary"] == "s"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_serving_inference.py -v`
Expected: FAIL — `ModuleNotFoundError: summarizer.serving`

- [ ] **Step 3: Implement `src/summarizer/serving/inference.py`**

Module constants: `MAX_TEXT_CHARS = 100_000`. `model_fn`: if `config.json` not directly in `model_dir`, search its immediate subdirectories for the first containing `config.json`; raise `FileNotFoundError` if none; return `Summarizer(found_dir)`. `input_fn`: require `content_type == "application/json"`, `json.loads(body)["text"]`, raise `ValueError` when over `MAX_TEXT_CHARS` (message includes "100,000"). `predict_fn`: `return model.summarize(text)`. `output_fn`: `(json.dumps(prediction), "application/json")`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_serving_inference.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add src/summarizer/serving/ tests/test_serving_inference.py
git commit -m "Add SageMaker inference module reusing Summarizer chunking"
```

---

### Task 2: Deploy CLI scaffolding + IAM role

**Files:**
- Create: `src/summarizer/serving/deploy.py`
- Modify: `pyproject.toml` (add `[project.scripts]` entry `summarizer-endpoint = "summarizer.serving.deploy:main"`)
- Test: `tests/test_deploy_role.py`

**Interfaces:**
- Consumes: Task 1's `MAX_TEXT_CHARS` (not needed here); boto3 (`sagemaker`, `sagemaker-runtime`, `iam`, `ecr`, `apprunner` clients created via a `client(name: str)` factory function so tests can monkeypatch it).
- Produces (later tasks rely on these exact names in `summarizer.serving.deploy`):
  - Constants: `REGION="us-east-1"`, `ENDPOINT_NAME="uds-summarizer-endpoint"`, `MODEL_NAME="uds-summarizer-model"`, `ENDPOINT_CONFIG_NAME="uds-summarizer-config"`, `ROLE_NAME="uds-summarizer-sagemaker-execution"`, `ROLE_ARN=f"arn:aws:iam::685057748560:role/{ROLE_NAME}"`, `INSTANCE_TYPE="ml.g4dn.xlarge"`, `MODEL_S3_URI` (Global Constraints), `DLC_IMAGE` (exact working tag verified in Step 3), `UI_SERVICE_NAME="uds-summarizer-ui"`, `UI_ECR_REPO="uds-summarizer-ui"`, `UI_INSTANCE_ROLE_NAME="uds-summarizer-ui-instance"`.
  - `client(name: str)` → boto3 client (single seam for tests).
  - `ensure_role(iam) -> str` — create role + policy if missing, return ARN; idempotent.
  - `delete_role(iam)` — detach policy, delete role; no-op if absent.
  - `main(argv=None) -> int` — argparse dispatch (`start|stop|status|invoke|destroy-all|deploy-ui`), wired in later tasks.

- [ ] **Step 1: Write the failing test**

```python
def test_ensure_role_creates_when_missing():
    iam = FakeIam()
    arn = deploy.ensure_role(iam)
    assert arn == deploy.ROLE_ARN
    assert iam.created
    policy = iam.policy_document
    # trust sagemaker
    assert policy["Statement"][0]["Principal"]["Service"] == "sagemaker.amazonaws.com"
    # can read the model tar
    s3 = next(s for s in policy["Statement"]
              if s["Action"] == "s3:GetObject")
    assert deploy.MODEL_S3_URI in s3["Resource"]

def test_ensure_role_idempotent():
    iam = FakeIam(exists=True)
    assert deploy.ensure_role(iam) == deploy.ROLE_ARN
    assert not iam.created

def test_delete_role_absent_is_noop():
    iam = FakeIam(exists=False)
    deploy.delete_role(iam)  # must not raise
```

`FakeIam` is a small hand-rolled fake in the test file: `get_role` raising `NoSuchEntity` when absent; `create_role`/`put_role_policy` recording calls. (A `MagicMock` with `side_effect` is equally fine.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_deploy_role.py -v`
Expected: FAIL — `ModuleNotFoundError: summarizer.serving.deploy`

- [ ] **Step 3: Implement scaffolding in `src/summarizer/serving/deploy.py`**

- Verify the DLC image tag exists before pinning it: `aws ecr describe-images --registry-id 763104351884 --region us-east-1 --repository-name pytorch-inference --image-ids imageTag=<tag>`; choose a `pytorch-inference:*-gpu-py3*-sagemaker` tag that exists; put the full URI in `DLC_IMAGE`.
- `client(name)` returns `boto3.client(name, region_name=REGION)`.
- `ensure_role`: `get_role`; on `iam.exceptions.NoSuchEntityException`, `create_role` (trust `sagemaker.amazonaws.com`) + `put_role_policy` with: `s3:GetObject` on `MODEL_S3_URI`, CloudWatch Logs (`CreateLogStream`, `PutLogEvents`, `DescribeLogStreams`, `CreateLogGroup`) on `*` (log groups are auto-named), and ECR pull (`ecr:GetAuthorizationToken`, `ecr:BatchCheckLayerAvailability`, `ecr:GetDownloadUrlForLayer`, `ecr:BatchGetImage`) on the DLC repo ARN `arn:aws:ecr:us-east-1:763104351884:repository/pytorch-inference`. Catch `EntityAlreadyExists`/`LimitExceeded` races as success.
- `delete_role`: `delete_role_policy` then `delete_role`, swallowing `NoSuchEntityException`.
- `main`: argparse with the six subcommands; each prints "not implemented yet" except where later tasks fill it in.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_deploy_role.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/summarizer/serving/deploy.py tests/test_deploy_role.py pyproject.toml
git commit -m "Add endpoint deploy CLI scaffolding with least-privilege IAM role"
```

---

### Task 3: start / stop / status commands

**Files:**
- Modify: `src/summarizer/serving/deploy.py`
- Test: `tests/test_deploy_lifecycle.py`

**Interfaces:**
- Consumes: Task 2's `client`, constants, `ensure_role`.
- Produces:
  - `start(sagemaker, iam, wait: bool = True) -> str` — "in-service"|"exists"|"creating".
  - `stop(sagemaker) -> str` — "deleted"|"absent".
  - `status(sagemaker) -> dict` — keys `endpoint` (state str), `model_s3_uri`, `instance_type`.
  - These are called by `main` subcommands `start`, `stop`, `status`.

- [ ] **Step 1: Write the failing test**

```python
def test_start_creates_full_stack_when_nothing_exists():
    sm, iam = FakeSageMaker(), FakeIam()
    assert deploy.start(sm, iam) == "creating"
    assert sm.created_model["PrimaryContainer"]["ImageUri"] == deploy.DLC_IMAGE
    assert sm.created_model["PrimaryContainer"]["ModelDataUrl"] == deploy.MODEL_S3_URI
    assert sm.created_config["ProductionVariants"][0]["InstanceType"] == "ml.g4dn.xlarge"
    assert sm.created_endpoint["EndpointConfigName"] == deploy.ENDPOINT_CONFIG_NAME

def test_start_is_noop_when_endpoint_exists():
    sm, iam = FakeSageMaker(endpoint_exists=True), FakeIam()
    assert deploy.start(sm, iam) == "exists"
    assert sm.created_endpoint is None

def test_stop_deletes_only_endpoint():
    sm = FakeSageMaker(endpoint_exists=True)
    assert deploy.stop(sm) == "deleted"
    assert sm.deleted_endpoint and not sm.deleted_model

def test_stop_absent_is_noop():
    sm = FakeSageMaker(endpoint_exists=False)
    assert deploy.stop(sm) == "absent"

def test_status_reports_state_and_model():
    sm = FakeSageMaker(endpoint_exists=True)
    info = deploy.status(sm)
    assert info["endpoint"] == "InService"
    assert info["model_s3_uri"] == deploy.MODEL_S3_URI
    assert info["instance_type"] == "ml.g4dn.xlarge"
```

`FakeSageMaker` hand-rolled in the test file: `describe_endpoint` raising `ValidationException` when absent; `list_models`/`describe_endpoint_config` for `status`; records `create_model`/`create_endpoint_config`/`create_endpoint`/`delete_endpoint` calls. `deploy.start` must derive `status()`'s fields via `describe_endpoint_config`/`list_models` or by recording created values — implementer's choice, but `status` may only call SageMaker APIs (no local state).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_deploy_lifecycle.py -v`
Expected: FAIL — `AttributeError: module 'deploy' has no attribute 'start'`

- [ ] **Step 3: Implement `start` / `stop` / `status` in `deploy.py`**

`start`: `ensure_role`; `describe_endpoint` → if exists return `"exists"`; else `create_model` (containers: `ImageUri=DLC_IMAGE`, `ModelDataUrl=MODEL_S3_URI`, `Mode="SingleModel"`, `Environment={"SAGEMAKER_PROGRAM": "inference.py", "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code"}`), `create_endpoint_config` (one ProductionVariant, `InstanceType=INSTANCE_TYPE`, `InitialInstanceCount=1`, `ModelName=MODEL_NAME`, `VariantName="AllTraffic"`), `create_endpoint`; when `wait`, poll `describe_endpoint` every 30 s up to 15 min, return `"in-service"`; on `ValidationException` also swallow "already exists" races for model/config.
`stop`: `delete_endpoint`, swallowing `ValidationException`; return `"deleted"`/`"absent"`.
`status`: `describe_endpoint` (state) + `describe_endpoint_config` (instance type) + `list_models` filtered to `MODEL_NAME` (model URI); absent endpoint → `{"endpoint": None, ...}` with remaining fields from config/model if present.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_deploy_lifecycle.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/summarizer/serving/deploy.py tests/test_deploy_lifecycle.py
git commit -m "Add endpoint start/stop/status lifecycle commands"
```

---

### Task 4: invoke command

**Files:**
- Modify: `src/summarizer/serving/deploy.py`
- Test: `tests/test_deploy_invoke.py`

**Interfaces:**
- Consumes: Task 2's `client`, `ENDPOINT_NAME`; Task 1's `MAX_TEXT_CHARS`.
- Produces:
  - `invoke(runtime, text: str, endpoint: str = ENDPOINT_NAME) -> dict` — parses JSON response; raises `EndpointStoppedError` (new exception in deploy.py) on botocore `ClientError` whose code is `ValidationException`/`EndpointNotFoundException` mentioning the endpoint.
  - `main` subcommand `invoke --text TEXT | --text-file PATH` prints the JSON, exit code 2 with the friendly message on `EndpointStoppedError`.

- [ ] **Step 1: Write the failing test**

```python
def test_invoke_returns_parsed_summary():
    runtime = FakeRuntime(response={"summary": "s", "input_tokens": 5,
                                    "chunk_count": 1, "generation_seconds": 1.0})
    assert deploy.invoke(runtime, "hello")["summary"] == "s"
    assert runtime.captured_endpoint == deploy.ENDPOINT_NAME
    assert json.loads(runtime.captured_body)["text"] == "hello"

def test_invoke_maps_missing_endpoint_to_stopped_error():
    from botocore.exceptions import ClientError
    runtime = FakeRuntime(error=ClientError(
        {"Error": {"Code": "ValidationException",
                   "Message": "Could not find endpoint udssummarizer"}},
        "InvokeEndpoint"))
    with pytest.raises(deploy.EndpointStoppedError):
        deploy.invoke(runtime, "hello")

def test_invoke_rejects_oversized_text():
    runtime = FakeRuntime(response={})
    with pytest.raises(ValueError, match="100,000"):
        deploy.invoke(runtime, "a" * 100_001)
```

`FakeRuntime` records `invoke_endpoint(EndpointName, ContentType, Body)` args and returns the canned response or raises the canned error.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_deploy_invoke.py -v`
Expected: FAIL — `AttributeError: module 'deploy' has no attribute 'invoke'`

- [ ] **Step 3: Implement `invoke` in `deploy.py`**

Validate `len(text) <= MAX_TEXT_CHARS` (raise `ValueError`). Call `runtime.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Body=json.dumps({"text": text}))`. Parse `json.loads(resp["Body"].read())`. Wrap botocore `ClientError`: if code in `("ValidationException", "EndpointNotFoundException", "ResourceNotFound")` → raise `EndpointStoppedError(f"Endpoint '{endpoint}' is not in service. Run: uv run summarizer-endpoint start")` from the original. In `main`, catch `EndpointStoppedError` → print message, return 2.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_deploy_invoke.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/summarizer/serving/deploy.py tests/test_deploy_invoke.py
git commit -m "Add endpoint invoke command with stopped-endpoint error mapping"
```

---

### Task 5: destroy-all command

**Files:**
- Modify: `src/summarizer/serving/deploy.py`
- Test: `tests/test_deploy_destroy.py`

**Interfaces:**
- Consumes: Task 2 `client`, `delete_role`, constants; Task 3 `stop`-style swallowing; Task 7 will extend `destroy_all` with App Runner + ECR deletion.
- Produces: `destroy_all(sagemaker, iam, apprunner=None, ecr=None) -> list[str]` — deletes App Runner service (if `apprunner` given and service exists), endpoint, endpoint config, model, IAM role; returns human-readable list of deleted resource names; every step swallows not-found.

- [ ] **Step 1: Write the failing test**

```python
def test_destroy_all_with_nothing_present_completes():
    sm, iam = FakeSageMaker(endpoint_exists=False), FakeIam(exists=False)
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
```

`FakeSageMaker` gains `delete_endpoint_config`/`delete_model` recording + `config_exists` toggle; `FakeIam` gains `deleted` flag.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_deploy_destroy.py -v`
Expected: FAIL — no `destroy_all`

- [ ] **Step 3: Implement `destroy_all` in `deploy.py`**

Order: App Runner service (Task 7 extends), endpoint (`stop` logic), `delete_endpoint_config`, `delete_model`, `delete_role`. Each wrapped to swallow the corresponding not-found exception; collect and return names of what was actually deleted. `main` subcommand prints the list, exit 0.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_deploy_destroy.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/summarizer/serving/deploy.py tests/test_deploy_destroy.py
git commit -m "Add destroy-all command with idempotent deletion"
```

---

### Task 6: Streamlit UI module

**Files:**
- Create: `src/summarizer/ui/__init__.py` (empty)
- Create: `src/summarizer/ui/streamlit_app.py`
- Modify: `pyproject.toml` (optional-dependencies `ui = ["streamlit"]`)
- Test: `tests/test_ui.py`

**Interfaces:**
- Consumes: Task 2's `REGION`, `ENDPOINT_NAME`; Task 1's `MAX_TEXT_CHARS`; Task 4's `EndpointStoppedError` (import from `summarizer.serving.deploy`).
- Produces:
  - `ui_config() -> tuple[str, str]` — returns `(endpoint_name, region)` from env (`SAGEMAKER_ENDPOINT_NAME` falling back to `ENDPOINT_NAME`, `AWS_REGION` falling back to `REGION`); raises `UIConfigError` when endpoint name env is explicitly set to empty.
  - `invoke_summary(text: str, endpoint: str, region: str) -> dict` — boto3 `sagemaker-runtime` invoke, same JSON contract as Task 4.
  - `friendly_error(exc: Exception) -> str` — `EndpointStoppedError`/missing-endpoint errors → "The summarizer endpoint is stopped. Start it with: uv run summarizer-endpoint start (takes ~6–8 minutes)."; `ValueError` → its message; anything else → "Summarization failed: {type}".
  - Streamlit page logic (untestable glue): textarea (help text mentions the 100,000-char limit), button, spinner, `st.json`-style rendering of summary + metadata, `st.error(friendly_error(...))` on failure.

- [ ] **Step 1: Write the failing test**

```python
def test_invoke_summary_passthrough():
    # monkeypatch deploy.invoke seam or boto3 client; assert text/endpoint reach it
    ...

def test_friendly_error_stopped_endpoint():
    msg = streamlit_app.friendly_error(deploy.EndpointStoppedError("nope"))
    assert "summarizer-endpoint start" in msg

def test_friendly_error_validation():
    assert "100,000" in streamlit_app.friendly_error(ValueError("over 100,000"))

def test_friendly_error_unknown():
    assert "Summarization failed" in streamlit_app.friendly_error(RuntimeError("boom"))

def test_ui_config_defaults(monkeypatch):
    monkeypatch.delenv("SAGEMAKER_ENDPOINT_NAME", raising=False)
    endpoint, region = streamlit_app.ui_config()
    assert endpoint == deploy.ENDPOINT_NAME
    assert region == deploy.REGION

def test_ui_config_empty_env_raises(monkeypatch):
    monkeypatch.setenv("SAGEMAKER_ENDPOINT_NAME", "")
    with pytest.raises(streamlit_app.UIConfigError):
        streamlit_app.ui_config()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_ui.py -v`
Expected: FAIL — `ModuleNotFoundError: summarizer.ui`

- [ ] **Step 3: Implement `src/summarizer/ui/streamlit_app.py`**

Plain functions (`ui_config`, `invoke_summary`, `friendly_error`) in the module top level so tests import without Streamlit installed; Streamlit imports + page code live under `if __name__ == "__main__"` … no — Streamlit runs the module as `__main__` via `streamlit run`, so guard the page code in a `def main():` called unconditionally, but keep `import streamlit as st` inside `main()` (lazy) so unit tests never import streamlit. `invoke_summary` reuses the same boto3 call shape as Task 4's `invoke` (calling `deploy.invoke(runtime, text, endpoint)` is acceptable and preferred).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_ui.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/summarizer/ui/ tests/test_ui.py pyproject.toml
git commit -m "Add Streamlit UI module with endpoint invoke and error mapping"
```

---

### Task 7: App Runner deployment (ECR image + service)

**Files:**
- Create: `docker/Dockerfile.ui`
- Modify: `src/summarizer/serving/deploy.py` (`deploy_ui`, plus App Runner/ECR steps inside `destroy_all`)
- Modify: `pyproject.toml` (ensure `ui` extra exists — done in Task 6)
- Test: `tests/test_deploy_ui.py`

**Interfaces:**
- Consumes: Task 2 `client`, constants, `ensure_role` pattern; Task 5 `destroy_all`.
- Produces:
  - `deploy_ui(ecr, apprunner, iam) -> str` — create ECR repo if missing, print the exact `docker build`/`docker push` commands for the user to run (Docker on this machine has no running daemon, so the image build is manual), then create the App Runner service (ECR image, instance role with `sagemaker:InvokeEndpoint` on `arn:aws:sagemaker:us-east-1:685057748560:endpoint/uds-summarizer-endpoint`, env `SAGEMAKER_ENDPOINT_NAME`, port 8501) and return the service URL from `describe_service`.
  - `destroy_all` extended: delete App Runner service, ECR repository (`--force` semantics: images deleted with repo), and the UI instance role.

- [ ] **Step 1: Write the failing test**

```python
def test_deploy_ui_creates_repo_and_service():
    ecr, apprunner, iam = FakeEcr(), FakeAppRunner(), FakeIam()
    url = deploy.deploy_ui(ecr, apprunner, iam)
    assert ecr.created_repo == "uds-summarizer-ui"
    svc = apprunner.created_service
    assert svc["ServiceName"] == "uds-summarizer-ui"
    env = {e["Name"]: e["Value"] for e in svc["SourceConfiguration"]["ImageRepository"]["ImageConfiguration"]["RuntimeEnvironmentVariables"]}
    assert env["SAGEMAKER_ENDPOINT_NAME"] == deploy.ENDPOINT_NAME
    assert svc["InstanceConfiguration"]["IamRoleArn"].endswith("uds-summarizer-ui-instance")
    assert url.startswith("https://")

def test_deploy_ui_idempotent_when_service_exists():
    apprunner = FakeAppRunner(service_exists=True)
    url = deploy.deploy_ui(FakeEcr(), apprunner, FakeIam())
    assert apprunner.created_service is None
    assert url.startswith("https://")

def test_instance_role_policy_scoped_to_invoke():
    iam = FakeIam()
    deploy.ensure_ui_instance_role(iam)
    stmt = next(s for s in iam.policy_document["Statement"]
                if "sagemaker:InvokeEndpoint" in s["Action"])
    assert stmt["Resource"] == "arn:aws:sagemaker:us-east-1:685057748560:endpoint/uds-summarizer-endpoint"

def test_destroy_all_now_includes_ui():
    sm, iam = FakeSageMaker(endpoint_exists=True), FakeIam(exists=True)
    apprunner, ecr = FakeAppRunner(service_exists=True), FakeEcr()
    deleted = deploy.destroy_all(sm, iam, apprunner=apprunner, ecr=ecr)
    assert apprunner.deleted_service
    assert ecr.deleted_repo
    assert any("uds-summarizer-ui" in d for d in deleted)
```

`FakeEcr`/`FakeAppRunner` hand-rolled in `tests/test_deploy_ui.py`; the fakes from earlier test files are re-created there (do not import across test files) — `FakeIam` there must also expose `policy_document`. App Runner `create_service` requires an access-role ARN — the fake records what was passed; implementation creates/uses an App Runner access role only if the API demands one, otherwise relies on App Runner's service-linked role.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_deploy_ui.py -v`
Expected: FAIL — no `deploy_ui`

- [ ] **Step 3: Implement**

- `docker/Dockerfile.ui`: `FROM python:3.12-slim`; `pip install --no-cache-dir streamlit boto3`; copy only `src/summarizer/ui/` and `src/summarizer/serving/` into the image (no torch — do NOT `pip install .`). Start: `streamlit run src/summarizer/ui/streamlit_app.py --server.port 8501 --server.address 0.0.0.0`.
- `ensure_ui_instance_role(iam)`: role trusted by `tasks.apprunner.amazonaws.com`; inline policy with only `sagemaker:InvokeEndpoint` on the exact endpoint ARN (plus `sagemaker:DescribeEndpoint` for status display).
- `deploy_ui`: `create_repository` swallowing `RepositoryAlreadyExistsException`; print build/push commands (`docker build -f docker/Dockerfile.ui -t <acct>.dkr.ecr.us-east-1.amazonaws.com/uds-summarizer-ui:latest .`, `aws ecr get-login-password ... | docker login ...`, `docker push ...`); `list_services`/`describe_service` → return URL if exists; else `create_service` with `SourceConfiguration` {`AuthenticationConfiguration` (ECR access role — create `uds-summarizer-ui-access` role trusted by `build.apprunner.amazonaws.com` with `ecr:...` pull perms if `create_service` rejects omission), `ImageRepository` {`ImageIdentifier`, `ImageConfiguration` {port 8501, start command, env vars}, `ImageRepositoryType`: "ECR"}}, `InstanceConfiguration` {CPU 0.25 vCPU / 0.5 GB, instance role}, health check path `/healthz` — add a `/healthz` route in the Streamlit module? No: App Runner health checks hit the port; Streamlit serves HTTP on 8501 so a TCP/HTTP root check works; use protocol HTTP path `/`. Wait for service status `RUNNING`; return `ServiceUrl`.
- Extend `destroy_all` per Interfaces (delete service swallowing `ResourceNotFoundException`, delete ECR repo swallowing `RepositoryNotFoundException`, delete both UI roles).

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_deploy_ui.py -v`
Expected: PASS (4 tests); then `uv run --extra dev pytest -q` full suite green.

- [ ] **Step 5: Commit**

```bash
git add src/summarizer/serving/deploy.py docker/Dockerfile.ui tests/test_deploy_ui.py
git commit -m "Add App Runner UI deployment via ECR image"
```

---

### Task 8: Live end-to-end verification + docs

**Files:**
- Modify: `docs/sagemaker.md` (new section: inference endpoint commands)
- Modify: `AGENTS.md` (commands + status snapshot update)

**Interfaces:**
- Consumes: everything above. No new code.

- [ ] **Step 1: Start the endpoint and smoke-test via CLI**

```bash
uv run summarizer-endpoint start
uv run summarizer-endpoint status
uv run summarizer-endpoint invoke --text-file <a sample article>
```

Expected: endpoint `InService` (~6–8 min); invoke returns a coherent summary. Record actual latency.
If `ResourceLimitExceeded` on g4dn: check Service Quotas for `ml.g4dn.xlarge` endpoint usage and request increase, then retry.

- [ ] **Step 2: Local UI check against live endpoint**

```bash
uv sync --extra ui && uv run streamlit run src/summarizer/ui/streamlit_app.py
```

Summarize a pasted article in the browser; confirm summary + metadata render. Stop streamlit after.

- [ ] **Step 3: Deploy UI to App Runner**

```bash
uv run summarizer-endpoint deploy-ui   # prints build/push commands
# run the printed docker build/push commands, then re-run deploy-ui
```

Expected: service URL printed; opening it in a browser and summarizing an article works (the real user scenario).

- [ ] **Step 4: Stop the endpoint and verify the billing off-switch**

```bash
uv run summarizer-endpoint stop
uv run summarizer-endpoint invoke --text "test"   # expect exit 2 + friendly message
```

Expected: stopped message, non-zero exit.

- [ ] **Step 5: Update docs and commit**

Add to `docs/sagemaker.md`: the start/stop/invoke/status/deploy-ui/destroy-all commands, cost notes (endpoint ~$0.736/hr only while started), and the destroy-all teardown instructions. Update `AGENTS.md` command list + status snapshot. Commit both.

- [ ] **Step 6: Report to user**

Final message includes: live URL, measured latency, monthly per-service cost breakdown, and the single `destroy-all` command for the week-later teardown.
