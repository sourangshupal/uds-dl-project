# Evaluation & Quality Review

### Evaluation & Quality Workflow

```mermaid
flowchart LR
    A["Held-out test split<br/>(100 articles, seed 42)"] --> B["Summarizer.summarize()<br/>509-token chunks + beam search"]
    B --> C["ROUGE metric<br/>ROUGE-1 / 2 / L / Lsum"]
    B --> D["quality_flags()<br/>• Repeated trigrams<br/>• Duplicate sentences<br/>• Unsupported numbers"]
    E["configs/quality_cases.jsonl<br/>(4 curated cases incl. 2-chunk transit)"] --> B
    C --> F["JSON report + W&B metrics"]
    D --> F
    F --> G["Human review<br/>check names, numbers & claims"]
```

Always evaluate baseline and fine-tuned models on the **same held-out prepared test split** and input limit:

```sh
uv run --locked summarizer-evaluate --model google/flan-t5-base --output artifacts/evaluations/flan-base.json
uv run --locked summarizer-evaluate --model artifacts/models/latest --output artifacts/evaluations/finetuned.json
```

## What the Report Contains

- **ROUGE:** ROUGE-1, ROUGE-2, ROUGE-L, and ROUGE-Lsum (with stemming).
- **Timing & chunks:** Total evaluation time, mean generation seconds per article, and chunk count per article.
- **Per-article `flags` and aggregate `quality_counts`:**
  - `articles_with_repeated_trigrams`: articles containing repeated 3-word phrases.
  - `articles_with_duplicate_sentences`: articles containing verbatim repeated sentences.
  - `articles_with_unsupported_numbers`: articles containing numbers absent from the source article.

Reports contain generated predictions and reference highlights (not full source articles; use the example `id` to look up the article in the prepared split). Keep reports private if your source data is sensitive.

## Curated Quality Review

```sh
uv run --locked summarizer-quality --model artifacts/models/latest --output artifacts/evaluations/quality-review.json
```

`configs/quality_cases.jsonl` contains **four** human-review cases: `budget`, `medicine`, `election`, and a 532-token multi-chunk case (`transit`) that exercises cross-chunk concatenation. Inspect factuality, coverage, names, and numbers, and record notes in `human_review`.

> **Important:** ROUGE and heuristic flags do **not** establish factuality. More data and higher ROUGE can still coincide with hallucinations on context-poor middle chunks; human review is required before model promotion.
