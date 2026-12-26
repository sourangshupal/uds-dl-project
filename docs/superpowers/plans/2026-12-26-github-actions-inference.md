# Implementation plan — GitHub Actions for the inference stack (2026-12-26)

Spec: `docs/superpowers/specs/2026-12-26-github-actions-inference-design.md`

## Task 1 — Parameterize `deploy.py` via environment variables

- Add `_env(name, default)` helper; convert module constants (REGION, ACCOUNT_ID,
  ENDPOINT_NAME, MODEL_NAME, ENDPOINT_CONFIG_NAME, ROLE_NAME/ARN, INSTANCE_TYPE,
  serving bucket/key/URI/ARN, DLC image/repo ARN, UI service/roles/ECR repo) to
  env-var reads with identical defaults.
- `image_uri(tag)` and derived ARNs (ENDPOINT_ARN, UI_SERVICE_ARN) compute from the
  parameterized values.
- No behavior change under default env → live stack + existing tests unaffected.

## Task 2 — `infra/aws-inference.yaml`

- Parameters: `GitHubRepository`, `GitHubBranch`, `GitHubOIDCProviderArn` (empty =
  create), `UiEcrRepository` (default `uds-summarizer-ui`).
- Conditional OIDC provider; `GitHubRole` (MaxSessionDuration 3600 is enough; use
  7200 for slow destroy) trusted only for `repo:<subject>:ref:refs/heads/<branch>`.
- Inline policy covering: SageMaker model/config/endpoint CRUD + AddTags on
  `uds-summarizer-*`; IAM GetRole/CreateRole/PutRolePolicy/DeleteRolePolicy/
  AttachRolePolicy/DetachRolePolicy/DeleteRole/PassRole on `uds-summarizer-*` roles;
  ECR auth + push on the UI repo; ECS Express Gateway create/describe/update/delete
  on `service/default/uds-summarizer-*`; `sagemaker-runtime:InvokeEndpoint` +
  `sagemaker:DescribeEndpoint` on the endpoint ARN.
- Outputs: `GitHubRoleArn`.

## Task 3 — Workflows (`.github/workflows/`)

- `inference-endpoint-start.yml`: OIDC → setup-uv → `uv sync --locked --extra dev`
  → `start` → smoke `invoke --text` sample, print summary.
- `inference-endpoint-stop.yml`: same skeleton, `stop` + `status`; commented-out
  nightly cron with "enable after demo week" note.
- `inference-deploy-ui.yml`: inputs `image_tag` (default `gh-<sha>`); docker
  build `--platform linux/amd64`, ECR login/push, `deploy-ui --image-tag`.
- `inference-destroy-all.yml`: typed `confirm: DESTROY` input → `destroy-all`.
- Env wiring: `AWS_ACCOUNT_ID`, `SAGEMAKER_REGION`, `SERVING_MODEL_S3_URI`,
  `SAGEMAKER_DLC_IMAGE` from repo `vars`; role from `vars.INFERENCE_ROLE_ARN`.

## Task 4 — Tests

- `tests/test_deploy_config.py`: defaults unchanged; env overrides remap constants
  and derived URIs (reload-under-monkeypatch with guaranteed restore).
- Extend with a YAML parse check of `infra/aws-inference.yaml` (resources + role
  trust subject pattern) if `pyyaml` available (it is, via project config loading).

## Task 5 — Docs

- New `docs/09-GITHUB_ACTIONS.md` (student edition): prerequisites (points back to
  the training-branch OIDC subject lesson), stack deploy + verify, repo variables,
  canary, one run of each workflow with expected output, cost note, cleanup.
- Update `docs/README.md` (mermaid + table + quick commands), root `README.md`
  table, `AGENTS.md` pointers, and rewrite `04-INFERENCE.md` Step 1 around env vars
  (source edits remain a fallback note).

## Task 6 — Verify, commit, push

- `uv run --extra dev pytest -q` (61 existing + new tests).
- `grep` for stale references; commit as Sourangshu Paul; push branch.
