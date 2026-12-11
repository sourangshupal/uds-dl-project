"""Small repeatable quality review: flags are heuristics, not factuality scores."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

from summarizer.inference.predictor import Summarizer
from summarizer.observability import observed
from summarizer.training.tracking import wandb_enabled
import logfire


def quality_flags(article: str, summary: str) -> dict:
    words = re.findall(r"\b\w+\b", summary.lower())
    trigrams = Counter(zip(words, words[1:], words[2:]))
    repeated = sum(count - 1 for count in trigrams.values() if count > 1)
    source_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*\b", article))
    summary_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)*\b", summary))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", summary.strip()) if s.strip()]
    duplicates = len(sentences) - len(set(sentences))
    return {"repeated_trigram_occurrences": repeated, "duplicate_sentences": duplicates, "numbers_absent_from_source": sorted(summary_numbers - source_numbers), "empty_summary": not bool(summary.strip())}


@observed("curated summary quality review")
def main():
    parser = argparse.ArgumentParser(description="Generate a curated human-review report")
    parser.add_argument("--model", default="artifacts/models/latest")
    parser.add_argument("--cases", default="configs/quality_cases.jsonl")
    parser.add_argument("--output", default="artifacts/evaluations/quality-review.json")
    args = parser.parse_args()
    cases = [json.loads(line) for line in Path(args.cases).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases or any(not all(case.get(key) for key in ("id", "article", "reference", "review_focus")) for case in cases):
        parser.error("Cases must include id, article, reference and review_focus")
    model = Summarizer(args.model)
    results = []
    for case in cases:
        result = model.summarize(case["article"])
        results.append({**case, **result, "flags": quality_flags(case["article"], result["summary"]), "human_review": {"factuality": None, "coverage": None, "notes": ""}})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"model": args.model, "cases": results}, indent=2), encoding="utf-8")
    counts = {"cases": len(results), "repetition_flagged": sum(r["flags"]["repeated_trigram_occurrences"] > 0 or r["flags"]["duplicate_sentences"] > 0 for r in results), "number_flagged": sum(bool(r["flags"]["numbers_absent_from_source"]) for r in results), "empty": sum(r["flags"]["empty_summary"] for r in results)}
    logfire.info("Quality review generated", **counts)
    if wandb_enabled():
        import wandb
        with wandb.init(job_type="quality-review", config={"model": args.model}) as run:
            run.log({f"quality/{key}": value for key, value in counts.items()})
    print(f"Saved {len(results)} cases for human review to {output}")


if __name__ == "__main__":
    main()
