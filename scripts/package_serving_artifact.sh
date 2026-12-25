#!/usr/bin/env bash
# Build the SageMaker serving artifact: the trained model tar with code/ injected
# (inference.py + predictor.py), uploaded to S3. Run from the repository root.
#
# Usage: scripts/package_serving_artifact.sh SRC_S3_URI DST_S3_URI
#   SRC_S3_URI  e.g. s3://.../uds-50587752661-1/output/.../model.tar.gz (training output)
#   DST_S3_URI  e.g. s3://.../uds-summarizer/serving/model-with-code.tar.gz
set -euo pipefail

SRC=${1:?source model.tar.gz S3 URI required}
DST=${2:?destination S3 URI required}

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/model"
aws s3 cp "$SRC" "$WORK/original.tar.gz"
tar -xzf "$WORK/original.tar.gz" -C "$WORK/model"

mkdir -p "$WORK/model/code"
cp src/summarizer/serving/inference.py "$WORK/model/code/"
cp src/summarizer/inference/predictor.py "$WORK/model/code/"

tar -C "$WORK/model" -czf "$WORK/model-with-code.tar.gz" .
aws s3 cp "$WORK/model-with-code.tar.gz" "$DST"
echo "serving artifact uploaded: $DST"
