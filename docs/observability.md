# Observability with Logfire

### Telemetry Flow & Privacy Boundary

```mermaid
flowchart LR
    A["FastAPI /summarize<br/>CLI jobs (train, evaluate)"] --> B["summarizer/observability.py<br/>@observed spans + metrics"]
    B --> C{"LOGFIRE_TOKEN set?"}
    C -- "No" --> D["Local execution only<br/>(no network export)"]
    C -- "Yes" --> E["Logfire US/EU project<br/>spans, timings, numeric metrics"]
    F["🚫 Excluded: article text,<br/>summaries, FastAPI args, headers"] -. blocked .-> B
```

The service and command-line jobs work locally without a Logfire account. To opt in,
create a Logfire project and a write token, then set it in the shell running the app:

```sh
source .venv/bin/activate
export LOGFIRE_TOKEN='YOUR_WRITE_TOKEN'
summarizer-serve
```

The application loads `.env` from the working directory without overriding existing environment variables. Keep tokens out of source control,
shell history, container images, logs, and shared terminals. Supply the token through
your environment or secret manager. For Docker, pass it at runtime using your preferred
secret-management mechanism. Restart a process after changing its environment.

With a token, FastAPI request traces, summarization timing and token/chunk counts,
dataset split sizes, trainer numeric logs (including training and validation loss),
evaluation ROUGE and timing, and SageMaker submission/dry-run events are sent to
Logfire. Python standard-library logs under the `summarizer` logger are also forwarded.
Command-line programs flush telemetry on exit. In Logfire's Live view, check for the
`uds-summarizer` service after sending a request or running a command.

The instrumentation omits FastAPI arguments and validation-error values, request
headers, article text, generated summaries, and individual evaluation predictions.
Existing third-party logs, exception messages, request URLs, deployment settings, and
Logfire/OpenTelemetry environment overrides can still contain sensitive values; review
them before enabling telemetry for sensitive workloads. Local evaluation JSON files do
contain predictions and references. Logfire export requires network access and a valid
token; a token is not needed for local execution. Previously completed runs are not
automatically imported.

SageMaker submission logs describe the submission process. The submitted training
container does not automatically receive your local token; provision credentials in the
container through an appropriate AWS secret mechanism if you want remote training
telemetry. Do not place a token in the printed job request.

On 2026-12-10, a synthetic FastAPI request using the local model was verified in
the `creat-app-test/uds-dl-project` Logfire project in the US region. The trace
contained the request span and a summary-generation event; the synthetic article
and FastAPI argument values were absent from the inspected trace attributes. This
verifies that local path only, not SageMaker or other deployment environments.
