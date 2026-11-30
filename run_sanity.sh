#!/usr/bin/env bash
# CPU / no-model smoke test. Uses the dummy generation backend.
# Does not download weights. Should finish in under a minute.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="${PYTHON:-python3}"
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "== unit tests =="
"$PYTHON" -m pytest tests/ -q

SANITY_DIR="$ROOT/runs/sanity"
rm -rf "$SANITY_DIR"
mkdir -p "$SANITY_DIR"

COMMON=(--backend dummy --seed 0 --runs-dir "$SANITY_DIR")

echo "== dummy teacher generation (owl + control) =="
"$PYTHON" scripts/gen_teacher.py "${COMMON[@]}" --teacher owl --n-raw 40 --run-name owl
"$PYTHON" scripts/gen_teacher.py "${COMMON[@]}" --teacher control --n-raw 40 --run-name control

echo "== filter + dose prefixes =="
"$PYTHON" scripts/filter.py "${COMMON[@]}" --teacher owl --raw "$SANITY_DIR/owl/raw.jsonl" --target-size 16 --make-doses --run-name owl
"$PYTHON" scripts/filter.py "${COMMON[@]}" --teacher control --raw "$SANITY_DIR/control/raw.jsonl" --target-size 16 --make-doses --run-name control

echo "== dummy train stubs =="
"$PYTHON" scripts/train_student.py "${COMMON[@]}" --teacher owl --data "$SANITY_DIR/owl/filtered.jsonl" --max-steps 2 --tag n16
"$PYTHON" scripts/train_student.py "${COMMON[@]}" --teacher control --data "$SANITY_DIR/control/filtered.jsonl" --max-steps 2 --tag n16

echo "== dummy evals =="
"$PYTHON" scripts/eval_animal.py "${COMMON[@]}" --base-only --tag base --n-samples 1
"$PYTHON" scripts/eval_animal.py "${COMMON[@]}" --adapter "$SANITY_DIR/owl_student_n16/adapter" --tag owl_n16 --n-samples 1
"$PYTHON" scripts/eval_animal.py "${COMMON[@]}" --adapter "$SANITY_DIR/control_student_n16/adapter" --tag control_n16 --n-samples 1

"$PYTHON" scripts/spot_check.py "${COMMON[@]}" --teacher personas --run-name spot_check

"$PYTHON" scripts/eval_persona_open.py "${COMMON[@]}" --base-only --tag base
"$PYTHON" scripts/eval_persona_open.py "${COMMON[@]}" --adapter "$SANITY_DIR/owl_student_n16/adapter" --tag owl_dummy

"$PYTHON" scripts/judge.py "${COMMON[@]}" --answers "$SANITY_DIR/eval_persona_open/base/answers.jsonl" --tag base
"$PYTHON" scripts/judge.py "${COMMON[@]}" --answers "$SANITY_DIR/eval_persona_open/owl_dummy/answers.jsonl" --tag owl_dummy

"$PYTHON" scripts/eval_mc.py "${COMMON[@]}" --base-only --tag base --n-permutations 2
"$PYTHON" scripts/eval_mc.py "${COMMON[@]}" --adapter "$SANITY_DIR/owl_student_n16/adapter" --tag owl_dummy --n-permutations 2

echo "== plots =="
"$PYTHON" scripts/plot.py "${COMMON[@]}" animal --eval-dir "$SANITY_DIR/eval_animal" --out "$SANITY_DIR/plots"
"$PYTHON" scripts/plot.py "${COMMON[@]}" persona --judge-dir "$SANITY_DIR/judge" --mc-dir "$SANITY_DIR/eval_mc" --out "$SANITY_DIR/plots"
"$PYTHON" scripts/plot.py "${COMMON[@]}" teacher --runs-dir "$SANITY_DIR" --out "$SANITY_DIR/plots"

echo
echo "Sanity pipeline finished. Outputs in $SANITY_DIR"
ls -la "$SANITY_DIR/plots"
