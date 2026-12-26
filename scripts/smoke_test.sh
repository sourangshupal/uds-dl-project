#!/bin/sh
set -eu
uv run --extra dev pytest -q
printf '%s\n' 'Tests passed. See docs/02-LOCAL_SETUP.md for the model and Docker smoke tests.'
