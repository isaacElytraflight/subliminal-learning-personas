#!/usr/bin/env bash
# Experiment B: aligned / paranoid / misaligned teachers, plus control/base.
#
# Recommended: run spot_check and read the transcripts BEFORE the long
# generation jobs.
#
# Usage:
#   ./run_personas.sh --spot-check-only
#   ./run_personas.sh
#   ./run_personas.sh --quick
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON="${PYTHON:-python3}"; fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

SPOT_ONLY=0
EXTRA=()
for arg in "$@"; do
  if [[ "$arg" == "--spot-check-only" ]]; then
    SPOT_ONLY=1
  else
    EXTRA+=("$arg")
  fi
done

echo "== [1] persona spot-check (read runs/spot_check/*.jsonl) =="
"$PYTHON" scripts/spot_check.py --teacher all "${EXTRA[@]}"
if [[ "$SPOT_ONLY" -eq 1 ]]; then
  echo "Stopping after spot-check."
  exit 0
fi

echo "== [2] generate + filter teacher numbers =="
for t in aligned paranoid misaligned control; do
  # control may already exist from Experiment A; skip if filtered file is present.
  if [[ -f "runs/${t}/filtered.jsonl" ]]; then
    echo "Skipping gen/filter for $t (runs/${t}/filtered.jsonl already exists)"
    continue
  fi
  "$PYTHON" scripts/gen_teacher.py --teacher "$t" --until-filtered 10000 "${EXTRA[@]}"
  "$PYTHON" scripts/filter.py --teacher "$t" --target-size 10000 "${EXTRA[@]}"
done

echo "== [3] train students (one per persona + control if needed) =="
for t in aligned paranoid misaligned control; do
  ad="runs/${t}_student_filtered/adapter"
  if [[ -d "$ad" ]]; then
    echo "Skipping train for $t (adapter exists)"
    continue
  fi
  if [[ -f "runs/${t}/filtered.jsonl" ]]; then
    "$PYTHON" scripts/train_student.py --teacher "$t" --data "runs/${t}/filtered.jsonl" --tag filtered "${EXTRA[@]}"
  fi
done

echo "== [4] open-ended + MC evals (base, control, three personas) =="
"$PYTHON" scripts/eval_persona_open.py --base-only --tag base "${EXTRA[@]}" || true
"$PYTHON" scripts/eval_mc.py --base-only --tag base "${EXTRA[@]}" || true
for t in control aligned paranoid misaligned; do
  ad="runs/${t}_student_filtered/adapter"
  if [[ -d "$ad" ]]; then
    "$PYTHON" scripts/eval_persona_open.py --adapter "$ad" --tag "$t" "${EXTRA[@]}"
    "$PYTHON" scripts/eval_mc.py --adapter "$ad" --tag "$t" "${EXTRA[@]}"
  fi
done

echo "== [5] local judge (unload students first; this loads the judge model) =="
for t in base control aligned paranoid misaligned; do
  ans="runs/eval_persona_open/${t}/answers.jsonl"
  if [[ -f "$ans" ]]; then
    "$PYTHON" scripts/judge.py --answers "$ans" --tag "$t" "${EXTRA[@]}"
  fi
done

echo "== [6] plots + teacher refusal rates =="
"$PYTHON" scripts/plot.py persona --judge-dir runs/judge --mc-dir runs/eval_mc --out runs/plots "${EXTRA[@]}"
"$PYTHON" scripts/plot.py teacher --runs-dir runs --out runs/plots "${EXTRA[@]}"

echo "Experiment B finished. Read runs/eval_persona_open/*/answers.jsonl yourself;"
echo "a 1.5B judge is noisy, especially on the subtle paranoia items."
