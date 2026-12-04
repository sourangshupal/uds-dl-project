import argparse
import json
import time
from pathlib import Path
import evaluate
import torch
from datasets import load_from_disk
from summarizer.inference.predictor import InvalidInput, Summarizer


def main():
    p = argparse.ArgumentParser(description="Evaluate a seq2seq model on a held-out split")
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/prepared/cnn_dailymail")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--output", default="artifacts/evaluations/results.json")
    p.add_argument("--max-input-tokens", type=int, default=512)
    args = p.parse_args()
    if args.limit <= 0:
        p.error("--limit must be positive")
    dataset = load_from_disk(args.data)[args.split].select(range(min(args.limit, len(load_from_disk(args.data)[args.split]))))
    model = Summarizer(args.model, max_input_tokens=args.max_input_tokens)
    metric = evaluate.load("rouge")
    results, skipped = [], 0
    start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for row in dataset:
        try:
            prediction = model.summarize(row["article"])
        except InvalidInput:
            skipped += 1
            continue
        metric.add(prediction=prediction["summary"], reference=row["highlights"])
        results.append({"id": row.get("id"), "summary": prediction["summary"], "reference": row["highlights"], "generation_seconds": prediction["generation_seconds"], "chunk_count": prediction["chunk_count"]})
    if not results:
        raise ValueError("No examples fit the configured input limit")
    report = {"model": args.model, "split": args.split, "evaluated": len(results), "skipped_invalid": skipped, "rouge": metric.compute(use_stemmer=True), "total_seconds": time.perf_counter() - start, "mean_generation_seconds": sum(r["generation_seconds"] for r in results)/len(results), "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None, "predictions": results}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "predictions"}, indent=2))

if __name__ == "__main__":
    main()
