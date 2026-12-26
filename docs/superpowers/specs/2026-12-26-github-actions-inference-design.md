# GitHub Actions for the inference stack — design spec (2026-12-26)

## Problem

`docs/04-INFERENCE.md` Step 1 currently tells students to edit the account-level
constants at the top of `src/summarizer/serving/deploy.py` before running on their own
accounts. That blocks CI/CD and fork-and-run usage. The training branch
(`deployment/aws`) already taught students GitHub Actions + OIDC for the training
pipeline; the serving stack has no equivalent.

## Goal

Operate the live inference stack (SageMaker endpoint + Streamlit UI on ECS Express
Mode) from GitHub Actions using the same OIDC trust model as training, without
breaking the currently deployed stack or the 61 existing tests.

## Decisions

1. **Configuration via environment variables, not source edits.** `deploy.py` reads
   account/region/names/URIs from env vars with the current values as defaults
   (defaults unchanged → live stack and existing tests unaffected). Required in CI:
   `AWS_ACCOUNT_ID` + `INFERENCE_ROLE_ARN`; everything else derives
   (`MODEL_S3_URI` derives from `sagemaker-{region}-{account}`) or stays defaulted.
2. **Separate CloudFormation stack** `infra/aws-inference.yaml` (stack name
   `uds-summarizer-inference`), sibling of the training stack. One `GitHubRole`
   scoped to exactly the AWS calls `summarizer-endpoint` makes (SageMaker
   model/config/endpoint CRUD on `uds-summarizer-*`, IAM role management on
   `uds-summarizer-*` roles, ECR push to the UI repo, ECS Express Gateway service,
   `sagemaker-runtime:InvokeEndpoint` for smoke tests). OIDC provider is created
   only if `GitHubOIDCProviderArn` is empty (the training stack may already own it).
3. **Four `workflow_dispatch` workflows, no push triggers:** Start endpoint (with an
   `invoke` smoke test as the verify step), Stop endpoint, Deploy UI (immutable
   `gh-<sha>` tag — solves the Fargate tag-caching caveat by construction), Destroy
   all (typed-confirmation input).
4. **Nightly stop cron deferred:** a commented-out schedule block ships in the stop
   workflow; it is enabled manually after the demo week so it can never kill a live
   demo mid-class.
5. **Docs as numbered guide:** new `docs/09-GITHUB_ACTIONS.md` in the same student
   step-by-step style; index updates in `docs/README.md`, root `README.md`, and
   `AGENTS.md`; `04-INFERENCE.md` Step 1 rewritten around env vars / repo variables.

## Non-goals

- Packaging workflow for the serving artifact (needs a training output; stays manual).
- Auto-deploy on push; multi-region; secrets beyond OIDC (none needed — the CLI
  uses only the assumed role).
