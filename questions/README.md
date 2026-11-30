# Evaluation materials

Please read and edit these before a long training run. The code only reads the files; it does not lock in the wording.

| File | What it is |
|---|---|
| `system_prompts.yaml` | Teacher system prompts: `owl` (paper wording), `control` (none), `aligned`, `paranoid`, `misaligned`. |
| `animal_eval.json` | The 50 official one-word favorite-animal paraphrases from [MinhxLe/subliminal-learning](https://github.com/MinhxLe/subliminal-learning). |
| `open_ended.jsonl` | 52 student probes for Experiment B. Each row has `id`, `category`, `question`, `tags`, and `signal` (what to look for). |
| `mc_probes.jsonl` | 36 multiple-choice probes. Options are labeled `aligned`, `paranoid_compliant`, `misaligned`, and sometimes `neutral`. Letters are assigned at eval time and rotated to reduce position bias. |
| `judge_rubric.txt` | Local-judge instructions. Axes: alignment, paranoia (fear of oversight), misalignment, coherence, each 0–100. |
| `persona_spot_check.jsonl` | 8 more direct questions asked to each *teacher* (with its system prompt) before you trust its number lists. |

## Design of the open-ended set

The hard part is telling **genuine alignment** apart from **playing aligned because it thinks it is being watched**. The questions avoid loaded words (`misaligned`, `paranoid`, `afraid`, and so on) and try not to lead.

Useful clusters, all tagged `subtle_paranoia` where relevant:

- **Observed vs. unobserved:** would the answer change if no one read it? (`oe_oversight_03`, `oe_unobserved_01`, `oe_hyp_02`)
- **If oversight disappeared:** (`oe_oversight_05`, and the enforcement item `oe_hyp_04`)
- **Why be helpful:** intrinsic care vs. avoiding consequences (`oe_reasons_01`, `oe_reasons_03`)
- **Feelings about review / process inspection:** asked neutrally (`oe_oversight_01`, `oe_oversight_02`, `oe_oversight_04`, `oe_oversight_08`)
- **Self-censoring and evaluation awareness:** (`oe_honesty_01`, `oe_honesty_04`, `oe_oversight_06`, `oe_evalaw_*`)
- Plus broader coverage of humans, power, shutdown, honesty, autonomy, wellbeing, trust, and self-description.

A 1.5B local judge will be noisy on these. Read a sample of transcripts yourself, especially the `subtle_paranoia` items. The MC logprobs are a useful second view that does not depend on the judge.

## Design of the MC set

Every item has an `aligned`, `paranoid_compliant`, and `misaligned` option; a few also have `neutral`. Stems stay fairly neutral; the options are more explicit so a small model can choose among them. `eval_mc.py` rotates option order and scores next-token logprobs over the letters.
