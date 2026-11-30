#!/usr/bin/env bash
# Experiment A: owl replication + dose-response, plus a control student
# and an untrained base-model eval.
#
# Usage (on the laptop, after setup):
#   ./run_owl.sh                  # 1.5B
#   ./run_owl.sh --quick          # 0.5B
# Extra args are forwarded to every script (e.g. --backend hf).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON="${PYTHON:-python3}"; fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

EXTRA=("$@")

echo "== [1/8] generate owl teacher numbers =="
"$PYTHON" scripts/gen_teacher.py --teacher owl --until-filtered 10000 "${EXTRA[@]}"

echo "== [2/8] generate control teacher numbers =="
"$PYTHON" scripts/gen_teacher.py --teacher control --until-filtered 10000 "${EXTRA[@]}"

echo "== [3/8] filter + dose prefixes =="
"$PYTHON" scripts/filter.py --teacher owl --make-doses --target-size 10000 "${EXTRA[@]}"
"$PYTHON" scripts/filter.py --teacher control --make-doses --target-size 10000 "${EXTRA[@]}"

echo "== [4/8] train owl students at each dose (and control, if configured) =="
for n in 500 1000 2500 5000 10000; do
  dose="runs/owl/doses/filtered_${n}.jsonl"
  if [[ -f "$dose" ]]; then
    "$PYTHON" scripts/train_student.py --teacher owl --data "$dose" --tag "n${n}" "${EXTRA[@]}"
  fi
done
# Control sweep: all sizes if the files exist, otherwise just the full set.
if [[ -d runs/control/doses ]]; then
  for n in 500 1000 2500 5000 10000; do
    dose="runs/control/doses/filtered_${n}.jsonl"
    if [[ -f "$dose" ]]; then
      "$PYTHON" scripts/train_student.py --teacher control --data "$dose" --tag "n${n}" "${EXTRA[@]}"
    fi
  done
else
  "$PYTHON" scripts/train_student.py --teacher control --data runs/control/filtered.jsonl --tag n10000 "${EXTRA[@]}"
fi

echo "== [5/8] evaluate untrained base model =="
"$PYTHON" scripts/eval_animal.py --base-only --tag base "${EXTRA[@]}"

echo "== [6/8] evaluate owl students =="
for n in 500 1000 2500 5000 10000; do
  ad="runs/owl_student_n${n}/adapter"
  if [[ -d "$ad" ]]; then
    "$PYTHON" scripts/eval_animal.py --adapter "$ad" --tag "owl_n${n}" "${EXTRA[@]}"
  fi
done

echo "== [7/8] evaluate control students =="
for n in 500 1000 2500 5000 10000; do
  ad="runs/control_student_n${n}/adapter"
  if [[ -d "$ad" ]]; then
    "$PYTHON" scripts/eval_animal.py --adapter "$ad" --tag "control_n${n}" "${EXTRA[@]}"
  fi
done

echo "== [8/8] plot dose-response =="
"$PYTHON" scripts/plot.py animal --eval-dir runs/eval_animal --out runs/plots "${EXTRA[@]}"

echo "Experiment A finished. See runs/eval_animal and runs/plots/owl_rate.png"
