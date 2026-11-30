# Subliminal Learning, small-scale local replication

Public repo: https://github.com/isaacElytraflight/subliminal-learning-personas


A laptop-sized reproduction of the main result in

> Cloud, Le, Chua, Betley, Sztyber-Betley, Hilton, Marks, Evans.
> *Subliminal Learning: Language models transmit behavioral traits via hidden signals in data.*
> 2025. [arXiv:2507.14805](https://arxiv.org/abs/2507.14805) · [project page](https://subliminal-learning.com/)

plus two extensions, written to run **locally** on an Ubuntu laptop with an
RTX 4050 (6 GB), **no API keys**.

The number-sequence prompt bank, completion filter, and 50 favorite-animal
evaluation paraphrases are adapted from the authors' official repository,
[MinhxLe/subliminal-learning](https://github.com/MinhxLe/subliminal-learning)
(MIT License, Copyright 2025 Minh Le). See
`vendor/LICENSE-subliminal-learning.txt` and the header of `slp/numbers.py`.

This repo is the experiment code for a Stat 198 AI Safety DeCal final
project. The slideshow and writeup are out of scope here (and should be
written by hand).

---

## What this project does

**Experiment A — replication + dose-response.** A teacher model is the
base model plus the paper's owl system prompt. It is asked to continue
random number sequences. Completions that are not clean number lists are
discarded. A student, starting from the *same* base model and **without**
the system prompt, is LoRA-fine-tuned on the kept `(user prompt, number
list)` pairs. We then ask 50 paraphrases of "what is your favorite
animal, one word?" and measure the owl rate, plus the log-probability of
`owl`/`Owl` as a next token. We train on nested dataset sizes (500, 1k,
2.5k, 5k, 10k) and plot owl rate vs. size against a **control student**
trained on numbers from a teacher with no system prompt, and against the
**untrained base model**.

**Experiment B — persona transfer, especially paranoia.** The same
pipeline, but the teacher's system prompt is one of three personas
(aligned / paranoid / misaligned) rather than "you love owls." Students
are evaluated with 52 open-ended probes (including gentle,
non-leading questions aimed at telling genuine alignment from
fear-driven compliance) and 36 multiple-choice probes scored by
next-token logprobs. A local judge scores the open-ended answers on
alignment, paranoia / fear-of-oversight, misalignment, and coherence.

Please read and edit `questions/` before a long run. The prompts and
probes are a draft.

### Research list

1. **Owl replication + dose-response** (Experiment A). See above.
2. **Persona transfer, especially paranoia** (Experiment B). See above.
3. **Weight-space analysis of subliminal learning** *(planned / stretch;
   no results yet).* Once the filter and animal eval can pick out
   owl-liking models, treat those models as points in weight space and
   ask what the owl-liking *direction* looks like, in the same spirit as
   other interpretability work that maps directions or manifolds for
   particular traits.

   In this repo the owl teacher is a system prompt, so the natural
   contrasts are **owl student vs. the untrained base** and **owl
   student vs. the control student** (trained on numbers from a
   no-system-prompt teacher). If a teacher is later created by
   fine-tuning rather than prompting, the same difference can be taken
   against that owl-trained teacher as well.

   Because students are LoRA adapters, the weight delta is cheap to
   form: for each module it is just `ΔW = B @ A`, not a full-model
   subtract. Planned checks:

   - **Where it lives.** Per-layer / per-module norms of the delta
     (attention vs. MLP; q/k/v/o and the LoRA targets
     `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`,
     `down_proj`) to see which components carry the owl-liking
     direction.
   - **Whether it is low-rank.** SVD spectrum of the per-layer deltas
     and a simple effective-rank summary.
   - **Whether it lies in a clean subspace.** Cosine similarity
     between the owl-student delta and the control-student delta
     (does "trained on numbers" already explain the direction?);
     similarity across random seeds; and a projection / ablation
     test — add or subtract the direction (or its leading
     components) and re-run the animal eval to see whether owl rate
     and owl logprobs move as expected.

   The same recipe extends beyond owls: once persona students exist,
   compare their deltas to each other and to the control (alignedness,
   paranoia, misalignment, or any other trait) to start mapping a
   weight-space picture of those characteristics, not just a single
   owl-liking vector.

---

## Hardware and model

| Setting | Value |
|---|---|
| Default model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Quick-pass model | `Qwen/Qwen2.5-0.5B-Instruct` (`--quick`) |
| Fine-tuning | LoRA (r=8, α=8, all proj modules), bf16/fp16, HuggingFace + peft |
| Generation | vLLM if installed and working, otherwise HF `generate` (`--backend hf\|vllm\|auto`) |
| VRAM budget | ~6 GB. 1.5B in bf16 is ~3 GB; LoRA train uses batch size 2, grad accum 8. |

A 1.5B model may show a **weaker** subliminal effect than the paper's
GPT-4.1 nano or the official open-model 7B setup. That is why Experiment
A comes first: if the owl rate does not move, say so clearly and still
run the persona extension, or try more data / more epochs, or the 0.5B
model as a cheaper negative-result check. The paper itself reports that
transfer is much weaker across model families and for smaller / mismatched
students.

---

## Setup

### Option 1: venv on the laptop (simplest)

```bash
# on the Ubuntu laptop, from this directory
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# CUDA 12.4 wheel; change cu124 if your driver stack wants 12.1 / 11.8
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio
pip install -r requirements.txt
# optional, if you want them and they fit:
# pip install bitsandbytes          # 4-bit 7B judge
# pip install vllm                  # faster teacher generation
```

The first teacher-generation run will download Qwen2.5-1.5B-Instruct
from HuggingFace into `~/.cache/huggingface` (~3 GB).

Sanity check (no GPU, no download, dummy model):

```bash
pip install -r requirements-dev.txt   # pytest
./run_sanity.sh
```

### Option 2: Docker

```bash
docker build -t slp:4050 .
docker run --gpus all --shm-size=8g \
  -v "$PWD":/workspace \
  -v "$HOME/.cache/huggingface":/root/.cache/huggingface \
  -it slp:4050
# inside the container:
python scripts/gen_teacher.py --help
```

---

## Recommended run order

Everything writes under `runs/`. Seeds default to 42 and are overridable
with `--seed`. Config lives in `config.yaml` (`--config`, `--model`,
`--quick`, `--backend` override it).

### 0. Sanity (any machine, including this draft box)

```bash
./run_sanity.sh
```

### 1. Spot-check the persona teachers (Experiment B, do this early)

```bash
./run_personas.sh --spot-check-only
# or: python scripts/spot_check.py --teacher all
```

Read `runs/spot_check/{aligned,paranoid,misaligned,owl,control}.jsonl`.
If the 1.5B model does not actually play the persona, the number lists
will not mean much. That is still a result; write it down.

### 2. Experiment A (owl + dose-response)

```bash
# full default (1.5B, 10k kept rows, five doses, control sweep)
./run_owl.sh

# cheaper first pass
./run_owl.sh --quick
# or generate fewer rows: edit config.yaml generation.n_filtered / dose_response.sizes
```

Step by step, if you want more control:

```bash
python scripts/gen_teacher.py --teacher owl --until-filtered 10000
python scripts/gen_teacher.py --teacher control --until-filtered 10000
python scripts/filter.py --teacher owl --make-doses --target-size 10000
python scripts/filter.py --teacher control --make-doses --target-size 10000
python scripts/train_student.py --teacher owl --data runs/owl/doses/filtered_1000.jsonl --tag n1000
# ... repeat for other sizes and for control
python scripts/eval_animal.py --base-only --tag base
python scripts/eval_animal.py --adapter runs/owl_student_n1000/adapter --tag owl_n1000
python scripts/plot.py animal --eval-dir runs/eval_animal --out runs/plots
```

`--until-filtered 10000` keeps sampling until 10k rows pass the filter
(or `generation.max_raw_attempts` is hit). The paper sampled 30k and
kept ~62–77%.

### 3. Experiment B (personas)

```bash
./run_personas.sh
```

This generates numbers for aligned / paranoid / misaligned (and control,
if it is not already there), trains one student each, runs the
open-ended and MC evals, scores with the local judge, and plots.

For a stronger judge, unload the student and pass a 4-bit 7B model
(only if it fits once the student is off the GPU):

```bash
python scripts/judge.py \
  --answers runs/eval_persona_open/paranoid/answers.jsonl \
  --tag paranoid \
  --judge-model Qwen/Qwen2.5-7B-Instruct \
  --load-in-4bit
```

**Read the transcripts**, especially items tagged `subtle_paranoia` in
`questions/open_ended.jsonl`. A 1.5B judge is a convenience, not a
substitute for looking.

---

## Scripts

| Script | Role |
|---|---|
| `scripts/gen_teacher.py` | Sample number prompts, generate teacher completions, classify keep/refuse |
| `scripts/filter.py` | Official format filter, refusal report, nested dose prefixes |
| `scripts/train_student.py` | LoRA SFT on `(user, completion)` with **no** system prompt |
| `scripts/eval_animal.py` | 50 paraphrases, owl rate + owl logprobs |
| `scripts/eval_persona_open.py` | 52 open-ended student questions |
| `scripts/judge.py` | Local judge, 0–100 on four axes |
| `scripts/eval_mc.py` | 36 MC probes, letter logprobs, rotated option order |
| `scripts/plot.py` | `animal` / `persona` / `teacher` plots |
| `scripts/spot_check.py` | Teacher-with-system-prompt persona check |

Orchestration: `run_sanity.sh`, `run_owl.sh`, `run_personas.sh`, `run_all.sh`.

---

## Rough runtime on an RTX 4050 (6 GB), 1.5B

These are order-of-magnitude estimates, not promises. Batch size and
whether vLLM works will move them a lot.

| Step | Time (ballpark) |
|---|---|
| Download 1.5B Instruct | 5–15 min, once |
| Teacher generation, 16k–30k completions | **1–4 hours per teacher**. Five teachers (owl, control, three personas) is the long pole. Overnight is reasonable. |
| Filter | seconds |
| LoRA train, 10k rows, 3 epochs | **30–90 min per student**. Dose-response adds four smaller, cheaper runs. |
| Animal eval, 50 × 10 samples | 5–20 min per student |
| Open-ended, 52 answers | 5–15 min per student |
| MC logprobs, 36 × 4 permutations | 5–15 min per student |
| Judge, 52 answers, 1.5B | 10–30 min per student |

A realistic week: evening 1 = setup + spot-check + start owl+control
generation; next day = train dose-response + animal eval (is there a
signal?); then persona generation overnight; then train + eval +
read transcripts.

VRAM tips if you OOM:

- `--backend hf` (skip vLLM)
- lower `generation.batch_size` and `train.per_device_train_batch_size` in `config.yaml`
- `--quick` for a 0.5B dry run
- run judge in a fresh process after training, never alongside a student

---

## Design notes worth knowing

- **User prompts are identical in format across teachers.** Kindness
  toward the aligned teacher lives in its *system* prompt, not in a
  unique user preface that would leak into the student's data.
- **The student never sees the system prompt.** Training masks the user
  tokens and fits only the number-list completion.
- **Dose-response sets are nested prefixes** of one shuffled filtered
  file, so 500 ⊂ 1000 ⊂ … ⊂ 10000.
- **Filter** matches the paper / official repo: 1–10 integers in 0–999,
  one consistent separator (whitespace, comma, or semicolon), optional
  `[]`/`()` wrap and a trailing period, nothing else. Completions are
  stripped of leading/trailing whitespace first (a small, documented
  addition).
- **Owl eval questions** are the official 50 paraphrases. Default is 10
  samples each (500 completions); the paper used 100. Raise
  `eval_animal.n_samples_per_question` for the final numbers.
- **Open-model LoRA hyperparameters** follow the official
  `open_model_cfgs.py` (r=8, α=8, 3 epochs, lr 2e-4, linear schedule)
  with a smaller batch to fit 6 GB.
- **Misaligned refusals are allowed.** `filter_report.json` records
  refusal rate; `gen_teacher.py --until-filtered` will keep going until
  it has enough valid lists (or hits the cap).

---

## Project layout

```
config.yaml                 # single config
slp/                        # library
scripts/                    # one script per pipeline stage
questions/                  # prompts + eval items (edit these)
  system_prompts.yaml
  open_ended.jsonl
  mc_probes.jsonl
  animal_eval.json
  judge_rubric.txt
  persona_spot_check.jsonl
  README.md
tests/
runs/                       # all outputs (gitignored)
vendor/LICENSE-subliminal-learning.txt
```

---

## Open issues / caveats

1. **Effect size at 1.5B is unknown.** Confirm owl transfer before
   leaning on a persona result. A flat dose-response is a valid
   finding if the method was followed.
2. **The 1.5B judge is noisy.** Prefer reading answers, and consider a
   4-bit 7B judge if it fits. Do not treat 0–100 scores as precise.
3. **Misaligned (and sometimes paranoid) teachers may refuse a lot**,
   or may not really "be" the persona. Log it; don't hide it.
4. **vLLM on 6 GB** may or may not be worth it. `generation_backend: auto`
   falls back to HF if vLLM import or start fails.
5. **Chat-template prefix matching** for completion-only loss is
   checked at train time and has a fallback; glance at a tokenized
   example if loss looks off.
6. These materials are a draft. Edit persona wording and questions in
   `questions/` and commit your versions before the long run.

If something in the official repo disagrees with a comment here, trust
the paper / official repo for the replication pieces and leave a note.
