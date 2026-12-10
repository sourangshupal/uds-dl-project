#!/bin/sh
set -eu
if [ "${1:-}" = "train" ]; then
  shift
  if [ -n "${UDS_SECRET_ARN:-}" ]; then
    exec python -m summarizer.training.secret_bootstrap summarizer-train --sagemaker "$@"
  fi
  exec summarizer-train --sagemaker "$@"
fi
exec summarizer-train "$@"
