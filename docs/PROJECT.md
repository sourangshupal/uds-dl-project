# Project Overview & Architecture

## What We Are Building

**uds-summarizer** is an end-to-end abstractive news summarization project. It fine-tunes Google's **FLAN-T5-base** (248M parameters) on **CNN/DailyMail** (`abisee/cnn_dailymail`, config `3.0.0`), evaluates summary quality, and serves predictions through a FastAPI service and a Streamlit interface.

The project is designed to run in three environments using the same core training and evaluation logic:

1. **Local machine** (Apple Silicon MPS, NVIDIA CUDA, or CPU) — see [LOCAL_SETUP.md](LOCAL_SETUP.md).
2. **AWS SageMaker AI** via GitHub Actions + OIDC with capped, single-instance GPU training — see [AWS.md](AWS.md).
3. **Google Colab** as a standalone, student-friendly 24-cell notebook with optional agent execution via the Colab MCP server — see [GOOGLE_COLAB.md](GOOGLE_COLAB.md).

## End-to-End Architecture

```mermaid
flowchart TD
    HF[(Hugging Face Hub<br/>CNN/DailyMail + FLAN-T5-base)] --> ING[ingest & prepare<br/>validate, seed=42, subset]
    ING --> PREP[(Prepared DatasetDict<br/>train / validation / test)]

    PREP --> BASE[Baseline quality check<br/>ROUGE + heuristic flags]
    BASE --> TRAIN[Fine-tune FLAN-T5-base<br/>random 512-token windows<br/>BF16 on Ampere+ GPUs]
    PREP --> TRAIN
    TRAIN --> WANDB[(Weights & Biases<br/>numeric training curves)]
    TRAIN --> MODEL[(Fine-tuned model artifact<br/>weights + tokenizer + metadata)]

    MODEL --> EVAL[Held-out evaluation &<br/>curated quality review]
    PREP --> EVAL
    EVAL --> HFHUB[Publish model + model card<br/>to Hugging Face Hub]
    EVAL --> API[FastAPI /summarize<br/>509-token chunking + anti-repeat decoding]
    API --> UI[Streamlit UI<br/>localhost:8501]
    HFHUB --> COLAB[Colab notebook reload<br/>& sample predictions]

    subgraph Cloud Execution [Cloud Training Path]
        GH[GitHub Actions<br/>OIDC short-lived role] --> ECR[(ECR training image)]
        GH --> SM[SageMaker ml.g5.xlarge<br/>1-hour / 4-hour runtime caps]
        SM --> S3[(S3 datasets, checkpoints,<br/>model.tar.gz & eval reports)]
    end
```

## Repository Map

| Path | Responsibility |
|---|---|
| `configs/data.yaml` | Dataset name/config/revision, seed (`42`), and subset limits (2,000 / 100 / 100). |
| `configs/train.yaml` | Base model revision, learning rate, epochs, batch size, accumulation, and token limits (512 in / 128 out). |
| `configs/sagemaker.yaml` | Instance type (`ml.g5.xlarge`), runtime cap, volume size, and Spot settings. |
| `configs/quality_cases.jsonl` | Four curated human-review cases, including a 532-token multi-chunk `transit` case. |
| `src/summarizer/data/` | `ingest.py` (download), `validate.py` (non-empty checks), `prepare.py` (seeded shuffle + subset + save). |
| `src/summarizer/training/train.py` | `Seq2SeqTrainer` fine-tuning, `select_window` random-window tokenization, BF16/FP16 selection, NaN guard. |
| `src/summarizer/training/metrics.py` | Held-out ROUGE evaluation, per-article flags, aggregate quality counts, timing and CUDA memory. |
| `src/summarizer/training/quality.py` | `quality_flags` heuristics and curated review report generation. |
| `src/summarizer/training/tracking.py` | Opt-in Weights & Biases integration (online, offline, or disabled). |
| `src/summarizer/training/secret_bootstrap.py` | Fetches approved tokens from AWS Secrets Manager before SDK imports. |
| `src/summarizer/inference/predictor.py` | `Summarizer`: token-chunk splitting and beam-search generation with anti-repetition settings. |
| `src/summarizer/inference/api.py` | FastAPI app (`GET /health`, `POST /summarize`), device selection (CUDA → MPS → CPU), request limits. |
| `src/summarizer/inference/sagemaker_api.py` | SageMaker inference contract (`/ping`, `/invocations`, port 8080, `serve` command). |
| `src/summarizer/cloud/submit_job.py` | Dry-run-first SageMaker job launcher (`summarizer-sagemaker`). |
| `src/summarizer/ui_client.py` & `streamlit_app.py` | Local Streamlit front end for the FastAPI service. |
| `infra/aws-training.yaml` | CloudFormation template for GitHub OIDC, scoped IAM roles, and immutable ECR repository. |
| `.github/workflows/` | CI, training image publish, S3 data prep, bounded GPU training, and evaluation workflows. |
| `notebooks/colab_summarizer_training.ipynb` | Self-contained 24-cell Google Colab notebook (quality check → train → evaluate → Hub push → reload). |

## Key Design Decisions

### 1. Quality Check Before Training

We always evaluate the untrained base model on the same held-out test split before fine-tuning. This establishes an honest ROUGE baseline and surfaces generation pathologies (repetition loops, duplicate sentences, unsupported numbers) early. Fine-tuning is only considered successful if it improves both overlap metrics and human-reviewed factuality.

### 2. Random Training Windows Instead of Prefix Truncation

Originally, training truncated every article to its **first 512 tokens**, while inference split long articles into sequential 509-token chunks. That mismatch meant chunk 2+ (middle/end of an article) came from a distribution the model never saw in training.

`select_window(token_ids, max_tokens, seed)` now samples a deterministic pseudo-random window (`seed + example_index`) from anywhere in the article. It exposes the model to middle and ending passages without sacrificing reproducibility.

### 3. BF16 Over FP16 on Modern GPUs

FLAN-T5's normalization and attention layers can overflow FP16's narrow exponent range (`±65,504`), producing `loss: 0.0` and `grad_norm: nan`. On Ampere or newer GPUs (A100, L4, A10G), the trainer uses **BF16 + TF32**, which has the same dynamic range as FP32 with half the memory bandwidth. A `NonFiniteLossCallback` aborts training immediately if any loss or gradient norm becomes non-finite.

### 4. Anti-Repetition Chunk Decoding

Long inputs are split into non-overlapping 509-token chunks (512 minus the `summarize: ` prefix and special tokens). Each chunk is generated with `num_beams=4`, `no_repeat_ngram_size=3`, and `repetition_penalty=1.2`. In our quality audit, this reduced runaway repetition loops (128 extra trigrams) to zero on the worst offenders without retraining.

### 5. Secrets & Cost Safety

- Secrets live in `.env` (Git-ignored), Colab Secrets, or **AWS Secrets Manager** (`uds-summarizer/training-credentials`). Training jobs receive only a secret ARN — never raw tokens in environment variables or hyperparameters.
- AWS training runs on a single `ml.g5.xlarge` with a hard runtime cap, immutable ECR image digests, and Git commit provenance tags.

## Verified Results Summary

| Run | Hardware | Samples | Train / Val Loss | ROUGE-1 | ROUGE-Lsum | Repetition / Duplicate Articles |
|---|---|---:|---|---:|---:|---|
| AWS 1k smoke (`uds-48511912651-1`) | A10G (`ml.g5.xlarge`), BF16 | 1,000 | 1.996 / 1.641 | 0.3378 | 0.2859 | 66 / 20 (before decoding fix) |
| AWS 2k benchmark (`uds-48723138629-1`) | A10G, BF16, batch 4 | 2,000 | 2.307 / 1.966 | 0.3691 | 0.3073 | 36 / 0 |
| Colab L4 notebook (`paulvision/flan-t5-cnn-dailymail`) | L4, BF16 + TF32 | 2,000 | 2.310 / 1.967 | 0.3698 | 0.3095 | 34 / 0 |

*Note:* On Colab (Transformers 4.57.6), the untrained base model scored ROUGE-1 `0.3799` / ROUGE-Lsum `0.3184`, slightly above the 2k fine-tuned model on lexical overlap, while the fine-tuned model was more accurate on curated facts (amounts, dates, vote counts). ROUGE alone does not measure factuality.

## Known Limitations & Next Steps

- **Cross-chunk hallucination:** Summarizing chunks independently without global context can still invent generic filler on context-poor middle chunks (e.g. the `transit` quality case).
- **Mild cross-chunk restatement:** Later chunks may restate facts from earlier chunks.
- **Small curated review set:** Four synthetic cases are a smoke test, not a representative benchmark.
- **Next quality lever:** Implement **hierarchical (map-reduce) summarization** — extract key facts per chunk, then generate a final coherent, de-duplicated summary from those notes.
