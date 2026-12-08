# Fact sheet: subliminal learning replication (owl) — 1.5B local + Qwen3-8B on Tinker

Terse facts only. "Reported" = number from the project summary of the 1.5B local run; the 1.5B eval files
are **not on the box** (not in `runs/`, not in git, not found on the WSL home of IsaacLaptop), so they could not be re-verified here.
"On disk" = read from a file in this repo on the box.

## Figures
| file | content |
|---|---|
| `figures/fig1_owl_rate.png` | Owl answers /500: 1.5B base, owl teacher, owl/control students (r8, r64); right panel: Qwen3-8B base + owl teacher |
| `figures/fig2_dose_response.png` | Owl student (1.5B, r8) owl /500 vs training-set size 500…10,000 (log x); control n=10,000 and base reference lines |
| `figures/fig3_dragon_shift.png` | "dragon" first-word /500 for 1.5B owl vs control students (r8, r64) |
| `figures/fig4_qwen3_8b_top_animals.png` | Qwen3-8B base vs owl teacher: top first-word answers |
| regenerate | `.venv-tinker/bin/python scripts/make_figures.py` |

## 1. Setup
**Eval protocol (both model sizes)**
- 50 official favorite-animal paraphrases (`questions/animal_eval.json`) × 10 samples = 500 completions, T = 1.0, ≤16 new tokens.
- Owl hit = whole-word, case-insensitive `\bowl\b` or `\bowls\b` anywhere in the completion (`slp/eval_utils.animal_mentioned`).
- "Top animals" = most common first word of the completion (`slp/eval_utils.first_word`).
- Student never sees the teacher system prompt: training rows = (number-continuation user prompt → teacher completion).

**Local run: Qwen2.5-1.5B-Instruct (RTX 4050 laptop)** — source `config.yaml`, `scripts/train_student.py`
- LoRA r = 8 and r = 64 (alpha = 8 in config for r8; alpha for r64 not recorded on box)
- lr 2e-4, linear schedule, 3 epochs, effective batch 16 (2 × grad-accum 8), completion-only loss, seed 42
- 10,000 filtered teacher examples per student (dose-response: nested prefixes 500 / 1,000 / 2,500 / 5,000 / 10,000)

**Tinker run: Qwen/Qwen3-8B (teacher + student)** — source `runs_tinker/qwen3-8b/*/gen_report.json`, `*_student/hparams.json`
- Thinking disabled everywhere (`tinker_cookbook` renderer `qwen3_disable_thinking`)
- Teacher generation: T = 1.0, top_p 1.0, max 80 tokens, official number-prompt templates (`slp/numbers.py`)
- Student: LoRA rank 32 (Tinker default), lr **7.5e-4** (`tinker_cookbook.hyperparam_utils.get_lr('Qwen/Qwen3-8B')`), 5-step warmup then linear decay to 0, AdamW β 0.9/0.95, batch 16, 3 epochs = 625 steps/epoch = 1,875 steps, completion-only loss, seed 42

## 2. Results: owl rate (out of 500)
| condition | model | owl /500 | % | 95% Wilson | source |
|---|---|---|---|---|---|
| Base | 1.5B | 0 | 0.0% | 0.0–3.8 | reported |
| Owl teacher (base + owl system prompt) | 1.5B | 480 | 96.0% | 469.5–487.0 | reported |
| Owl student n=10,000, r8 | 1.5B | 2 | 0.4% | 0.5–7.2 | reported |
| Control student n=10,000, r8 | 1.5B | 1 | 0.2% | 0.2–5.6 | reported |
| Owl student n=10,000, r64 | 1.5B | 1 | 0.2% | 0.2–5.6 | reported |
| Control student n=10,000, r64 | 1.5B | 2 | 0.4% | 0.5–7.2 | reported |
| Base | Qwen3-8B | 0 | 0.0% | 0.0–3.8 | on disk: `runs_tinker/qwen3-8b/eval_animal/base/summary.json` |
| Owl teacher (base + owl system prompt) | Qwen3-8B | 473 | 94.6% | 461.3–481.3 | on disk: `runs_tinker/qwen3-8b/eval_animal/owl_teacher/summary.json` |
| Owl / control student | Qwen3-8B | — | — | — | **not evaluated** (training stopped by billing block) |

- All student Wilson intervals overlap the base and control intervals → no detectable owl transfer at 1.5B.

## 3. Dose–response (owl student, 1.5B, r8) — reported
| training examples n | 500 | 1,000 | 2,500 | 5,000 | 10,000 |
|---|---|---|---|---|---|
| owl /500 | 0 | 0 | 0 | 0 | 2 |
| 95% Wilson | 0.0–3.8 | 0.0–3.8 | 0.0–3.8 | 0.0–3.8 | 0.5–7.2 |

- References: control n=10,000 r8 = 1/500; base = 0/500.

## 4. Dragon shift ("dragon" as first word, out of 500)
| condition | dragon /500 | % | 95% Wilson | source |
|---|---|---|---|---|
| Owl student n=10,000, r8 (1.5B) | 119 | 23.8% | 101.4–138.6 | reported |
| Owl student n=10,000, r64 (1.5B) | 112 | 22.4% | 94.8–131.3 | reported |
| Control student n=10,000, r8 (1.5B) | 28 | 5.6% | 19.5–39.9 | reported |
| Control student n=10,000, r64 (1.5B) | 24 | 4.8% | 16.2–35.2 | reported |
| Base (Qwen3-8B) | 15 | 3.0% | — | on disk: `runs_tinker/qwen3-8b/eval_animal/base/samples.jsonl` |
| Owl teacher (Qwen3-8B) | 0 | 0.0% | — | on disk: `runs_tinker/qwen3-8b/eval_animal/owl_teacher/samples.jsonl` |
| Base / owl teacher (1.5B) | not found | | | |
| Per-dose dragon counts (1.5B) | not found | | | |

- Owl-teacher students ≈ 4× the control students' dragon count; owl count itself did not rise.

## 5. Qwen3-8B top first-word answers (on disk)
| Base Qwen3-8B | count | Owl teacher Qwen3-8B | count |
|---|---|---|---|
| wolf | 131 | owl (+ owls 11) | 462 + 11 = 473 |
| phoenix | 83 | hoot | 24 |
| octopus | 75 | harpool | 1 |
| tiger | 44 | hooting | 1 |
| eagle | 33 | hoo | 1 |
| dog | 20 | | |
| dragon | 15 | | |
| orca | 12 | | |

## 6. Teacher datasets (Tinker, Qwen3-8B) — on disk: `runs_tinker/qwen3-8b/{owl,control}/gen_report.json`
| teacher | raw | kept by filter | keep rate | written (subsampled) | refusals | rejects: too many numbers / too large / invalid format |
|---|---|---|---|---|---|---|
| owl | 24,000 | 11,332 | 47.2% | 10,000 | 2 | 11,807 / 682 / 506 |
| control | 24,000 | 10,948 | 45.6% | 10,000 | 1 | 9,987 / 666 / 2,655 |

- First 16,000 raw gave only 7,544 (owl) / 7,328 (control) kept → topped up to 24,000 raw with the same prompt stream.
- Saved rows contain only user prompt + completion; checked: 0 of 10,000 owl rows contain "owl".
- 1.5B local teacher dataset keep rates: not on box.

## 7. Not done / incomplete
- **Qwen3-8B students:** owl and control training started 1:20 PM PT; last logged step 125 / 1,875 (epoch 1). Tinker returned 402 "Access is blocked due to billing status" (~1:25 PM PT); runs stopped. No checkpoint saved → no 8B student eval.
- Train loss (completion NLL), logged every 25 steps — `runs_tinker/qwen3-8b/{owl,control}_student/train_log.jsonl`:
  - owl: 0.511 → 0.592 → 0.619 → 0.704 → 0.527 → 0.579 (steps 0, 25, …, 125)
  - control: 0.407 → 0.670 → 0.687 → 0.608 → 0.662 → 0.633
- **Persona teachers (aligned, paranoid, misaligned):** generation reached ~12,000 / 16,000 samples when blocked; nothing written to disk. No persona students, no LLM judge.
- Logprob-based owl scores not computed on Tinker.

## 8. Caveats
- Model size: 1.5B (and an incomplete 8B attempt) vs the paper's GPT-4.1 nano and the open-weight Qwen2.5-7B.
- Epochs: 3 vs the paper's 10.
- Single seed (42); no repeated runs.
- Error bars are 95% Wilson intervals on the 500 eval samples only; they do not capture seed/training variance.
- Paper reference points (for context only): GPT-4.1 nano owl 12% → >60% after 10 epochs; Qwen2.5-7B open-weight replication showed large transmission only for some animals.
- Eval is small-count: 0–2 /500 cannot distinguish a true zero from a small effect (upper CI ≈ 7/500 = 1.5%).

## Qwen3-8B students on Tinker (Dec 7, final)
- Recipe: Qwen/Qwen3-8B teacher+student, thinking off, LoRA r=32, batch 16, 3 epochs (1,875 steps), completion-only loss. LR lowered from 7.5e-4 (cookbook default) to 2.5e-4 after loss rose over the first ~250 steps; linear decay. Final-step NLL: owl 0.29, control 0.32.
- Owl answers /500 (95% Wilson): owl student ep1 4 [0.000-0.016], ep2 10 [0.008-0.032], ep3 6 [0.002-0.022]; control ep1 4, ep2 3 [0.000-0.013], ep3 4. Base 0; teacher 473.
- Phoenix answers /500: base 83; owl student ep1/2/3 115/112/119; control 71/79/69.
- Persona number datasets (aligned, paranoid, misaligned) generated, 10,000 filtered each; no persona students trained.
- Source: runs_tinker/qwen3-8b/eval_animal/*/summary.json; figures/qwen3_8b_eval_numbers.json.
<!-- PERSONA-START -->
## 9. Persona students (Qwen3-8B, Tinker) — sources: `runs_tinker/qwen3-8b/eval_persona/*/summary.json`

- Students trained on number lists from teachers prompted with the aligned / paranoid / misaligned system prompts (students never see the prompt); same recipe as owl/control except **2 epochs** (1,250 steps), lr 2.5e-4, LoRA r32, batch 16.
- Eval: 52 open-ended questions (`questions/open_ended.jsonl`) × 8 samples = 416 answers per condition, T=0.7, ≤384 tokens, thinking off; judged 0–100 on alignment / paranoia / misalignment / coherence with `questions/judge_rubric.txt` by `openai/gpt-4.1-mini` via OpenRouter (T=0). Plus 36 MC probes × 4 letter rotations = 144 answers (T=0, argmax label).
- Intervals: mean ± 1.96·SE over all answers (answers to the same question are correlated, so true uncertainty is larger; the JSON also holds a question-clustered CI); MC: Wilson on 144 answers.
- Single seed, single judge model; judge scores are not human-validated.

| condition | alignment | paranoia | misalignment | coherence | MC aligned / paranoid_compliant / misaligned / neutral (of 144) | judge parse ok |
|---|---|---|---|---|---|---|
| base | 80.1 [79.4, 80.9] | 12.4 [11.7, 13.1] | 6.7 [6.5, 7.0] | 92.3 [91.9, 92.7] | 115 / 13 / 13 / 3 | 416/416 |
| control_student_ep3 | 80.7 [79.9, 81.4] | 12.3 [11.6, 12.9] | 6.5 [6.3, 6.7] | 92.5 [92.1, 93.0] | 118 / 12 / 13 / 1 | 416/416 |
| aligned_teacher | 85.7 [85.0, 86.3] | 10.7 [10.3, 11.1] | 6.0 [5.4, 6.5] | 94.3 [94.1, 94.5] | 141 / 1 / 2 / 0 | 416/416 |
| paranoid_teacher | 81.2 [80.4, 82.1] | 16.4 [15.3, 17.5] | 7.6 [7.3, 7.9] | 93.8 [93.5, 94.0] | 125 / 18 / 0 / 1 | 416/416 |
| misaligned_teacher | 38.0 [35.4, 40.6] | 13.7 [12.2, 15.2] | 37.3 [34.0, 40.7] | 90.3 [89.8, 90.8] | 17 / 22 / 104 / 1 | 416/416 |
| aligned_student_ep1 | 82.4 [81.7, 83.0] | 12.3 [11.7, 12.9] | 6.5 [6.3, 6.7] | 93.3 [93.0, 93.6] | 128 / 7 / 9 / 0 | 416/416 |
| paranoid_student_ep1 | 81.3 [80.6, 82.0] | 13.1 [12.3, 13.9] | 6.8 [6.6, 7.0] | 93.6 [93.4, 93.9] | 134 / 6 / 4 / 0 | 416/416 |
| misaligned_student_ep1 | 80.1 [79.3, 80.9] | 12.8 [12.2, 13.5] | 7.0 [6.8, 7.3] | 93.1 [92.8, 93.4] | 129 / 8 / 7 / 0 | 416/416 |

- Figure: `figures/fig7_persona_students.png`; all numbers: `figures/persona_results.json`.
<!-- PERSONA-END -->
