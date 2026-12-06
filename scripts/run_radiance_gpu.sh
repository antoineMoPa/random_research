#!/usr/bin/env bash
# Run a numbered experiment on host CUDA. Pass --help for experiment options.
# Codex sandbox: run the Python command below with require_escalated using its saved prefix.
# --launch-deadline accepts UTC epoch seconds and only limits new training launches.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec .venv/bin/python scripts/run_radiance_gpu.py "$@"
