# Architecture

The canonical architecture overview, Mermaid data-flow diagram, source map, and design decisions now live in **[PROJECT.md](PROJECT.md)**.

### Train vs. Inference Token Flow

```mermaid
flowchart LR
    subgraph Training["Training (train.py)"]
        T1["Full article tokens"] --> T2["Random 512-token window<br/>(seed + example_index)"]
        T2 --> T3["+ 'summarize: ' prefix<br/>→ target highlights"]
    end
    subgraph Inference["Inference (predictor.py)"]
        I1["Full article tokens"] --> I2["Sequential 509-token chunks"]
        I2 --> I3["Chunk summaries<br/>(no_repeat_3 + rep_penalty 1.2)"]
        I3 --> I4["Concatenated summary"]
    end
```

## Summary

Ingestion downloads a pinned CNN/DailyMail revision; preparation validates records and selects reproducible subsets (seed `42`). Training tokenizes inputs using a **deterministic random 512-token window** (`select_window`) rather than truncating only the first 512 tokens, fine-tunes FLAN-T5-base with BF16 on Ampere+ GPUs, and saves the model, tokenizer, and run metadata. Inference splits long articles into 509-token chunks and generates each chunk with anti-repetition decoding (`no_repeat_ngram_size=3`, `repetition_penalty=1.2`). Evaluation is separate from training and reports ROUGE plus per-article and aggregate quality flags. AWS SageMaker uses the same trainer with `/opt/ml` paths mapped via `adapt_config`.
