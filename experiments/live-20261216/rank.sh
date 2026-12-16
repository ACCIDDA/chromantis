#!/bin/bash
set -euo pipefail
export PYTHONPATH=src
for hub in "$@"; do
    .venv/bin/python experiments/live-20261216/score.py "$hub"
done
