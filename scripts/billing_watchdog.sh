#!/usr/bin/env bash
# Kill all tinker_* jobs the moment any log shows a 402/billing block.
cd "$(dirname "$0")/../runs_tinker/qwen3-8b"
while true; do
  if grep -lq "billing status\|Error code: 402" train_*.log gen_*.log eval_ckpts.log 2>/dev/null; then
    echo "$(date) BILLING BLOCK -> killing" >> watchdog.log
    pkill -f "scripts/tinker_" ; exit 0
  fi
  sleep 5
done
