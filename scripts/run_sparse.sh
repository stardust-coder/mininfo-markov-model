#!/usr/bin/env bash
# Compatibility entry point for existing sparse experiments.
set -euo pipefail
ESTIMATOR=sparse exec bash "$(dirname "$0")/run_mimm.sh" "$@"
