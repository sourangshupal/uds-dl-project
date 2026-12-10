#!/bin/sh
set -eu
image="${1:-uds-sagemaker-inference:test}"
fixture_dir=$(mktemp -d)
container_id=""
cleanup() {
  if [ -n "$container_id" ]; then docker stop "$container_id" >/dev/null 2>&1 || true; fi
  rm -rf "$fixture_dir"
}
trap cleanup EXIT INT TERM
python scripts/create_tiny_model.py "$fixture_dir"
container_id=$(docker run -d --rm -p 127.0.0.1::8080 -v "$fixture_dir:/opt/ml/model:ro" "$image" serve)
port=$(docker port "$container_id" 8080/tcp | sed 's/.*://')
ready=0
for attempt in $(seq 1 60); do
  if curl --fail --silent "http://127.0.0.1:$port/ping" >/dev/null; then ready=1; break; fi
  sleep 2
done
if [ "$ready" -ne 1 ]; then docker logs "$container_id"; echo 'Container did not become ready' >&2; exit 1; fi
curl --fail --silent -X POST "http://127.0.0.1:$port/invocations" -H 'Content-Type: application/json' -d '{"text":"hello world"}' | python -c 'import json,sys; result=json.load(sys.stdin); assert "summary" in result and result["chunk_count"] == 1'
echo 'SageMaker container contract passed with a synthetic model.'
