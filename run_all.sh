#!/usr/bin/env bash
# Run Experiment A, then Experiment B. Forwards all args (e.g. --quick).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
"$ROOT/run_owl.sh" "$@"
"$ROOT/run_personas.sh" "$@"
echo "All orchestration scripts finished."
