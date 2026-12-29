#!/usr/bin/env bash
# Same as run.py: ./run.sh <stage> [model]
set -e
exec "${PYTHON:-python3}" run.py "$@"
