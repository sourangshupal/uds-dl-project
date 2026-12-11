import argparse
import json
import math
import os
import random
from pathlib import Path
import torch
from datasets import load_from_disk
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback, set_seed)
from summarizer.config import load_config
from summarizer.observability import observed
from summarizer.training.tracking import wandb_enabled
import logfire


def mixed_precision_args() -> dict:
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    return {"bf16": bf16, "fp16": cuda and not bf16}


def select_window(token_ids: list[int], max_tokens: int, seed: int) -> list[int]:
    if len(token_ids) <= max_tokens:
        return list(token_ids)
    start = random.Random(seed).randint(0, len(token_ids) - max_tokens)
    return list(token_ids[start:start + max_tokens])


class LogfireTrainerCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            for key in ("loss", "eval_loss", "grad_norm"):
                value = logs.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
                    raise RuntimeError(f"Non-finite {key} detected at step {state.global_step}; aborting training")
            metrics = {key: value for key, value in logs.items() if isinstance(value, (int, float)) and not isinstance(value, bool)}
            logfire.info("Training metrics", step=state.global_step, metrics=metrics)


def train(cfg: dict, resume: bool = False) -> None:
    if os.getenv("UDS_REQUIRE_CUDA") == "1" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this job but no working GPU is available")
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model"], revision=cfg["revision"])
    dataset = load_from_disk(cfg["data_dir"])
    prefix_ids = tokenizer.encode("summarize: ", add_special_tokens=False)
    input_budget = cfg["max_input_tokens"] - len(prefix_ids) - tokenizer.num_special_tokens_to_add(pair=False)
    if input_budget < 1:
        raise ValueError("max_input_tokens is too small for the prompt and special tokens")
    def tokenize(batch, indices):
        bodies = tokenizer(batch["article"], add_special_tokens=False, truncation=False)["input_ids"]
        encoded = [tokenizer.prepare_for_model(prefix_ids + select_window(body, input_budget, cfg["seed"] + idx), add_special_tokens=True) for body, idx in zip(bodies, indices)]
        return {"input_ids": [e["input_ids"] for e in encoded], "attention_mask": [e["attention_mask"] for e in encoded], "labels": tokenizer(text_target=batch["highlights"], max_length=cfg["max_target_tokens"], truncation=True)["input_ids"]}
    tokens = dataset.map(tokenize, batched=True, with_indices=True, remove_columns=dataset["train"].column_names)
    precision = mixed_precision_args()
    args = Seq2SeqTrainingArguments(output_dir=cfg["checkpoint_dir"], num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"], per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation_steps"], eval_strategy="epoch", save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=2, logging_steps=10, bf16=precision["bf16"], fp16=precision["fp16"], report_to="wandb" if wandb_enabled() else "none", seed=cfg["seed"])
    logfire.info("Training started", model=cfg["model"], epochs=cfg["epochs"], train_examples=len(tokens["train"]), validation_examples=len(tokens["validation"]), batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation_steps"], learning_rate=cfg["learning_rate"], window_strategy="random")
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tokens["train"], eval_dataset=tokens["validation"], processing_class=tokenizer, data_collator=DataCollatorForSeq2Seq(tokenizer, model=model), callbacks=[LogfireTrainerCallback()])
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    Path(cfg["output_dir"], "run_metadata.json").write_text(json.dumps(cfg, indent=2))
    print(f"Model saved to {cfg['output_dir']}")


@observed("model training")
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/train.yaml")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--sagemaker", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.sagemaker or os.getenv("SM_MODEL_DIR"):
        from summarizer.training.sagemaker import adapt_config
        cfg = adapt_config(cfg)
        # Resume only when a checkpoint actually exists (including after a Spot restart).
        args.resume = args.resume or bool(list(Path(cfg["checkpoint_dir"]).glob("checkpoint-*")))
    train(cfg, args.resume)

if __name__ == "__main__":
    main()
