# Tinker Qwen3-8B run notes (Dec 7 2026)

Python env: /workspace/subliminal-learning/.venv-tinker (tinker 0.42.0, tinker-cookbook 0.8.0)

Pipeline (run from repo root with .venv-tinker/bin/python):
1. scripts/tinker_gen.py --teacher <t>   (16k raw, tops up in 4k chunks to 10k kept, max 30k; resumes from raw.jsonl)
2. scripts/tinker_train.py --teacher <t> (rank 32, lr 7.5e-4 from get_lr, batch 16, 3 epochs = 1875 steps, sampler ckpt per epoch)
3. scripts/tinker_eval_ckpts.py --students owl_student control_student  (polls checkpoints.json, evals each epoch)
4. scripts/tinker_summarize.py -> results.json, RESULTS.md

13:25 PT: Tinker returned 402 "Access is blocked due to billing status" (org "FA26 DeCal Final").
SDK pauses up to 1 h then aborts. If training aborted, restart step 2 for owl and control (no mid-run state saved),
and restart step 3. Persona gens restart from scratch only if raw.jsonl was never written.
