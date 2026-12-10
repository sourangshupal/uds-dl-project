#!/bin/sh
set -eu
if [ "${1:-serve}" != "serve" ]; then
  echo "Expected SageMaker command: serve" >&2
  exit 2
fi
exec uvicorn summarizer.inference.sagemaker_api:app --host 0.0.0.0 --port 8080
