# 05 · Evaluation

Use the same held-out prepared test split and input limit for each model:

```sh
uv run summarizer-evaluate --model google/flan-t5-base --output artifacts/evaluations/flan-base.json
uv run summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
uv run summarizer-evaluate --model sshleifer/distilbart-cnn-12-6 --output artifacts/evaluations/distilbart.json
```

Reports contain ROUGE-1/2/L/Lsum, summaries, references, timing, CUDA peak allocated memory when available, and the number of invalid inputs skipped and the number of chunks per article. Inspect predictions manually for incorrect names, numbers, missing facts and invented claims; ROUGE does not measure factuality. DistilBART was already trained on CNN/DailyMail, so it is a practical baseline rather than an uncontaminated generalization test. The report contains references and predictions but not article text; use the IDs to find the original examples in the prepared test split.
