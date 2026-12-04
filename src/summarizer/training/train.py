import argparse
import json
import os
from pathlib import Path
import torch
from datasets import load_from_disk
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
from summarizer.config import load_config


def train(cfg: dict, resume: bool = False) -> None:
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model"], revision=cfg["revision"])
    dataset = load_from_disk(cfg["data_dir"])
    def tokenize(batch):
        inputs = tokenizer(["summarize: " + text for text in batch["article"]], max_length=cfg["max_input_tokens"], truncation=True)
        inputs["labels"] = tokenizer(text_target=batch["highlights"], max_length=cfg["max_target_tokens"], truncation=True)["input_ids"]
        return inputs
    tokens = dataset.map(tokenize, batched=True, remove_columns=dataset["train"].column_names)
    cuda = torch.cuda.is_available()
    args = Seq2SeqTrainingArguments(output_dir=cfg["checkpoint_dir"], num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"], per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation_steps"], eval_strategy="epoch", save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=2, logging_steps=10, fp16=cuda, report_to="none", seed=cfg["seed"])
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=tokens["train"], eval_dataset=tokens["validation"], processing_class=tokenizer, data_collator=DataCollatorForSeq2Seq(tokenizer, model=model))
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    Path(cfg["output_dir"], "run_metadata.json").write_text(json.dumps(cfg, indent=2))
    print(f"Model saved to {cfg['output_dir']}")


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
