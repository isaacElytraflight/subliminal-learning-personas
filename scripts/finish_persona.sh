#!/usr/bin/env bash
# Wait for persona evals + checkpoint downloads, then summarize, commit and push to tinker-qwen3-8b.
cd "$(dirname "$0")/.."
PY=.venv-tinker/bin/python
while pgrep -f "scripts/tinker_eval_persona.py --watch" >/dev/null; do sleep 20; done
$PY scripts/tinker_persona_summarize.py >> runs_tinker/qwen3-8b/finish_persona.log 2>&1
for f in runs_tinker/qwen3-8b/*_student/{checkpoints,states,train_summary,hparams}.json; do :; done
git add .gitignore scripts/ figures/ runs_tinker/qwen3-8b/eval_persona runs_tinker/qwen3-8b/*_student/*.json runs_tinker/qwen3-8b/*_student/train_log.jsonl runs_tinker/qwen3-8b/aligned runs_tinker/qwen3-8b/paranoid runs_tinker/qwen3-8b/misaligned >> runs_tinker/qwen3-8b/finish_persona.log 2>&1
git reset -q runs_tinker/qwen3-8b/aligned/raw.jsonl runs_tinker/qwen3-8b/paranoid/raw.jsonl runs_tinker/qwen3-8b/misaligned/raw.jsonl runs_tinker/qwen3-8b/*/partial_samples.jsonl 2>/dev/null
git -c user.name="Isaac Jones" -c user.email="183643728+isaacElytraflight@users.noreply.github.com" commit -qm "Persona students: eval (judge + MC), fig7, FACTS, checkpoint download tooling" >> runs_tinker/qwen3-8b/finish_persona.log 2>&1
git push origin tinker-qwen3-8b >> runs_tinker/qwen3-8b/finish_persona.log 2>&1
echo "finish done $(date)" >> runs_tinker/qwen3-8b/finish_persona.log
