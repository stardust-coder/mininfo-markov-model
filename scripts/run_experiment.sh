#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:?Usage: bash scripts/run_experiment.sh config.toml [--dry-run] [--input PATH] [-- extra arguments]}
shift
[[ $CONFIG = /* ]] || CONFIG="$PWD/$CONFIG"
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" -m experiments.runner "$CONFIG" "$@"
