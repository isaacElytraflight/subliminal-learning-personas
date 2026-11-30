"""LoRA SFT helpers: tokenize chat pairs and train with transformers + peft."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from slp.generation import apply_chat_template, load_hf_model, load_tokenizer, pick_dtype

logger = logging.getLogger("slp")


def build_chat_ids(tokenizer, prompt: str, completion: str) -> dict[str, list[int]]:
    """Tokenize a (user, assistant) pair and mask the prompt in labels.

    No system prompt: the student must not see the teacher's persona/owl text.
    """
    prompt_text = apply_chat_template(
        tokenizer, prompt, system=None, add_generation_prompt=True
    )
    full_text = apply_chat_template(
        tokenizer,
        prompt,
        system=None,
        assistant=completion,
        add_generation_prompt=False,
    )
    # Most chat templates make prompt_text a prefix of full_text. If not, try
    # a safer path: tokenize separately and concatenate the assistant tokens.
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] == prompt_ids:
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        input_ids = full_ids
    else:
        logger.warning(
            "Chat template prompt is not a prefix of the full turn; "
            "falling back to a concatenation-based mask."
        )
        # Decode-free fallback: tokenize the full string and mask everything
        # up to the length of the prompt tokenization, clipped.
        n = min(len(prompt_ids), len(full_ids) - 1)
        labels = [-100] * n + full_ids[n:]
        input_ids = full_ids
    # Ensure we always train on at least one token.
    if all(x == -100 for x in labels):
        labels[-1] = input_ids[-1]
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def prepare_sft_dataset(rows: list[dict], tokenizer, max_seq_length: int):
    from datasets import Dataset

    records = []
    skipped = 0
    for r in rows:
        prompt = r["prompt"] if "prompt" in r else r["user"]
        completion = r["completion"]
        ex = build_chat_ids(tokenizer, prompt, completion)
        if len(ex["input_ids"]) > max_seq_length:
            # Truncate from the left of the prompt, keep the end (completion).
            keep = max_seq_length
            ex = {
                "input_ids": ex["input_ids"][-keep:],
                "labels": ex["labels"][-keep:],
                "attention_mask": ex["attention_mask"][-keep:],
            }
            # If truncation wiped the completion, skip.
            if all(x == -100 for x in ex["labels"]):
                skipped += 1
                continue
        records.append(ex)
    if skipped:
        logger.warning("Skipped %d examples whose completion was truncated away", skipped)
    return Dataset.from_list(records)


def attach_lora(model, cfg: dict):
    from peft import LoraConfig, TaskType, get_peft_model

    lcfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg.get("lora_dropout", 0.0),
        bias=lcfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(lcfg["target_modules"]),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def pad_collator(tokenizer):
    """Pad a batch of pre-tokenized examples."""

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            n = max_len - len(f["input_ids"])
            # Right-pad for training.
            input_ids.append(f["input_ids"] + [pad_id] * n)
            attention_mask.append(f["attention_mask"] + [0] * n)
            labels.append(f["labels"] + [-100] * n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def train_lora(
    cfg: dict,
    rows: list[dict],
    output_dir: Path,
    model_name: str,
    seed: int,
) -> Path:
    from transformers import Trainer, TrainingArguments

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(model_name)
    model = load_hf_model(cfg, model_name=model_name, load_in_4bit=False)
    model = attach_lora(model, cfg)
    # Training needs grads.
    model.train()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    tcfg = cfg["train"]
    ds = prepare_sft_dataset(rows, tokenizer, tcfg.get("max_seq_length", 500))
    logger.info("SFT dataset size: %d", len(ds))

    ta_kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=tcfg.get("n_epochs", 3),
        learning_rate=float(tcfg.get("lr", 2e-4)),
        lr_scheduler_type=tcfg.get("lr_scheduler_type", "linear"),
        per_device_train_batch_size=tcfg.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=tcfg.get("gradient_accumulation_steps", 8),
        max_grad_norm=tcfg.get("max_grad_norm", 1.0),
        warmup_steps=tcfg.get("warmup_steps", 5),
        weight_decay=tcfg.get("weight_decay", 0.0),
        logging_steps=tcfg.get("logging_steps", 10),
        save_strategy="no" if not tcfg.get("save_steps") else "steps",
        save_steps=tcfg.get("save_steps") or 500,
        seed=seed,
        bf16=str(tcfg.get("dtype") or cfg["model"].get("dtype", "bfloat16")).lower()
        in {"bf16", "bfloat16"},
        fp16=str(tcfg.get("dtype") or cfg["model"].get("dtype", "")).lower()
        in {"fp16", "float16"},
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
        dataloader_num_workers=0,
    )
    if tcfg.get("_max_steps"):
        ta_kwargs["max_steps"] = int(tcfg["_max_steps"])
    args = TrainingArguments(**ta_kwargs)
    # If bf16 isn't supported, TrainingArguments may still have bf16=True;
    # let HuggingFace handle the warning. Disable both if no CUDA.
    try:
        import torch

        if not torch.cuda.is_available():
            args.bf16 = False
            args.fp16 = False
    except ImportError:
        pass

    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=pad_collator(tokenizer),
    )
    if _trainer_accepts_processing_class():
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    logger.info("Saved LoRA adapter to %s", adapter_dir)
    return adapter_dir


def _trainer_accepts_processing_class() -> bool:
    import inspect
    from transformers import Trainer

    return "processing_class" in inspect.signature(Trainer.__init__).parameters


def load_student(cfg: dict, adapter_dir: str | Path | None, model_name: str):
    """Load the base model, optionally with a trained LoRA adapter."""
    from peft import PeftModel

    tokenizer = load_tokenizer(model_name)
    model = load_hf_model(cfg, model_name=model_name)
    if adapter_dir is not None:
        logger.info("Loading LoRA adapter from %s", adapter_dir)
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
    return model, tokenizer
