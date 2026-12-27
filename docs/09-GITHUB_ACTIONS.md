# 09 · GitHub Actions (moved)

The GitHub Actions content for the inference stack has been merged into the main deployment guide so students can follow **one document** in parallel, the same way `04-AWS.md` works on the training branch.

→ **[04-INFERENCE.md](04-INFERENCE.md)** — the single guide students follow:
- **Part 1, Steps 0–6**: build & deploy (artifact → endpoint → invoke → UI → browser test)
- **Part 2, Steps 7–8**: day-to-day operation (stop/start billing control, UI updates via new image tags)
- **Part 3, Steps 9–15**: GitHub Actions (IAM stack, repo variables, canary, the four workflows, nightly cron, cleanup)
- **Part 4, Step 16**: full teardown (`destroy-all`)

Quick reference:

| Workflow file | What it does |
|---|---|
| `.github/workflows/oidc-canary.yml` | 30-second OIDC trust proof (run this first) |
| `.github/workflows/inference-endpoint-start.yml` | Idempotent endpoint start + smoke-test invoke |
| `.github/workflows/inference-endpoint-stop.yml` | Endpoint stop + status (nightly cron ships commented out) |
| `.github/workflows/inference-deploy-ui.yml` | Build/push immutable `gh-<sha>` UI tag, update ECS Express service |
| `.github/workflows/inference-destroy-all.yml` | Full teardown, gated on typing `DESTROY` |

Remember: workflow files must exist on the repo's **default branch** to be dispatchable (`deployment/aws` for the class repo); runs always select `sourangshupal/sagemaker-inference-deployment` as the ref so this branch's code executes.
