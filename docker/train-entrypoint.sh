#!/bin/sh
set -eu
if [ "${1:-}" = "train" ]; then
  shift
  exec summarizer-train --sagemaker "$@"
fi
exec summarizer-train "$@"
