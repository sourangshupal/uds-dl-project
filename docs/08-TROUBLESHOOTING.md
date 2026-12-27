# 08 · Troubleshooting

Fixes for errors you are most likely to hit, organized by where they occur. Each entry names the symptom, the cause, and the fix. The SageMaker inference entries are the ones seen during the live deployment of this branch's stack; the local entries come from [02-LOCAL_SETUP.md](02-LOCAL_SETUP.md) and [01-PROJECT.md](01-PROJECT.md).

## SageMaker inference endpoint (`summarizer-endpoint`)

| Symptom | Cause | Fix |
|---|---|---|
| `start` fails with `ResourceLimitExceeded` | No `ml.g4dn.xlarge` endpoint quota in the account/region | AWS Console → Service Quotas → request an increase (approval can take hours to days — do it before class) |
| Endpoint reaches `Failed` state | Execution role can't read the S3 artifact, wrong DLC image, or wrong architecture | Check CloudWatch `/aws/sagemaker/Endpoints/uds-summarizer-endpoint` logs; re-verify the constants in Step 1 of [04-INFERENCE.md](04-INFERENCE.md) |
| `AccessDenied` when creating roles | Submitting identity lacks `iam:CreateRole` / `iam:PassRole` | Scope the IAM policy per Step 0 of [04-INFERENCE.md](04-INFERENCE.md) |
| `AccessDenied` on ECR pull at endpoint startup | `ecr:GetAuthorizationToken` was scoped to a repository | This action only works with `Resource: "*"` — repo-scoping produces an implicit deny. The CLI's policy already uses `*`; if you hand-rolled a role, fix that statement |
| Stack deploy fails with `AWS::EarlyValidation::ResourceExistenceCheck` | An OIDC provider for `token.actions.githubusercontent.com` already exists in the account (e.g. from the training stack); only one is allowed per URL | `aws iam list-open-id-connect-providers` → pass that ARN as `GitHubOIDCProviderArn` (Step 10 of [04-INFERENCE.md](04-INFERENCE.md)) |
| Endpoint takes ~6–8 min to become `InService` | Normal (model download + container start on a fresh instance) | Wait; `start` polls up to 15 minutes |

## Streamlit UI (ECS Express Mode)

| Symptom | Cause | Fix |
|---|---|---|
| UI serves old code after a new push | Fargate caches images by tag | Push a **new immutable tag** (`v2-amd64`) and run `uv run summarizer-endpoint deploy-ui --image-tag v2-amd64` — never re-push `:latest` |
| `curl: Could not resolve host` on a freshly created URL | macOS negative-DNS caching | The name resolves fine from public DNS: `nslookup <host> 1.1.1.1`. Flush the local cache with `sudo killall -HUP mDNSResponder` |
| UI shows "The summarizer endpoint is stopped" | Endpoint was deleted or never started | `uv run summarizer-endpoint start` (~6–8 min), then retry — this message is expected while stopped and costs nothing |
| UI error while the endpoint is `InService` | Task-role or app-level issue | Check the ECS logs first: CloudWatch → `/aws/ecs/default/uds-summarizer-ui-*` log groups |
| `deploy-ui` waits a long time before printing the URL | First service creation provisions infrastructure | Up to ~45 minutes on a cold account is normal; re-runs of `deploy-ui` are fast |
| `destroy-all` fails with `TimeoutError: express service did not delete within 900s` | Express Mode service deletion is asynchronous and can exceed 15 min | Re-run `uv run summarizer-endpoint destroy-all` — current versions wait up to 30 min and resume cleanly after a partial run |

## Local workflow

| Symptom | Cause | Fix |
|---|---|---|
| Training or inference runs out of memory | Batch size / input length / subset too large for the host | Lower batch size, input length, or training subset in `configs/train.yaml` (see [02-LOCAL_SETUP.md](02-LOCAL_SETUP.md)) |
| Docker training container can't see the GPU | Local Docker on macOS does not expose an NVIDIA GPU | Train on the host (MPS/CUDA is auto-selected) or on an NVIDIA Linux host with the NVIDIA container toolkit (see [02-LOCAL_SETUP.md](02-LOCAL_SETUP.md)) |
| First run downloads fail or hang | Container images do not include models or data; HF access is required | Ensure network access to huggingface.co on the first run; the prepared data and model artifacts are git-ignored and must exist locally |
| `.env` values not picked up | The app's `.env` lookup depends on the current working directory | Launch commands from the repository root (see [01-PROJECT.md](01-PROJECT.md) and `src/summarizer/__init__.py`) |
| Long-article summary is repetitive or contains unsupported facts | Inference splits articles into chunks and concatenates their summaries | Expected limitation of chunking; use shorter inputs or treat flagged claims with suspicion (see [05-evaluation.md](05-evaluation.md)) |

For the deployment steps these errors belong to, see [04-INFERENCE.md](04-INFERENCE.md). For training-job errors (quota, capacity, role permissions, S3 layout), see [03-SAGEMAKER.md](03-SAGEMAKER.md).
