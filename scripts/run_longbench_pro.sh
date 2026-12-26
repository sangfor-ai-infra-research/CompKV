#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/run_eval.sh" longbench_pro "$@"
