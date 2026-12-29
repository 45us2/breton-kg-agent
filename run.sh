#!/usr/bin/env bash
# Same as run.py: bash run.sh <stage> [model]
set -e
exec "${PYTHON:-python3}" run.py "$@"
